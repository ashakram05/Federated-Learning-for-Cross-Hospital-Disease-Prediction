"""Run a measured Flower federation over local TCP in four worker processes."""
import argparse
import asyncio
from contextlib import ExitStack
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from importlib.metadata import version
from ipaddress import ip_address
import json
import os
from pathlib import Path
import socket
import ssl
import statistics
import subprocess
import sys
import tempfile
import time

TASKS = {
    "cardiovascular": ("cardiovascular", "", "cardio"),
    "diabetes_full": ("diabetes", "full_", "Diabetes_binary"),
    "diabetes_reduced": ("diabetes", "reduced_", "Diabetes_binary"),
}
HOST = "127.0.0.1"
HOSPITALS = "ABC"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def create_local_certificate(directory):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Flower loopback test")])
    now = datetime.now(timezone.utc)
    certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
                   .public_key(key.public_key()).serial_number(x509.random_serial_number())
                   .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(hours=4))
                   .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
                   .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip_address(HOST))]), critical=False)
                   .sign(key, hashes.SHA256()))
    cert_path = directory / "loopback.pem"
    key_path = directory / "loopback.key"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    return cert_path, key_path


async def verify_tls(port, certificate):
    try:
        _, writer = await asyncio.open_connection(HOST, port, ssl=ssl.create_default_context())
    except ssl.SSLCertVerificationError:
        pass
    else:
        writer.close()
        await writer.wait_closed()
        raise RuntimeError("The loopback certificate unexpectedly passed default trust verification")
    context = ssl.create_default_context(cafile=str(certificate))
    context.set_alpn_protocols(["h2"])
    _, writer = await asyncio.open_connection(HOST, port, ssl=context)
    try:
        connection = writer.get_extra_info("ssl_object")
        return {"version": connection.version(), "verified_server_identity": HOST,
                "untrusted_certificate_rejected": True}
    finally:
        # This probe verifies the handshake without opening an HTTP/2 session.
        writer.transport.abort()
        await writer.wait_closed()


def prepare(task, directory):
    disease, prefix, target = TASKS[task]
    root = Path("data/processed/revised_v1") / disease
    train = root / f"{prefix}train.csv"
    validation = root / f"{prefix}validation.csv"
    summary = json.loads(Path("results/revised_partition_summary.json").read_text())[disease]
    hashes = {"train": hashlib.sha256(train.read_bytes()).hexdigest(),
              "validation": hashlib.sha256(validation.read_bytes()).hexdigest()}
    if hashes["train"] != summary["source_sha256"][train.as_posix()]:
        raise ValueError("Training file does not match the partition summary")
    owners = {}
    counts = {}
    for client in summary["clients"]:
        hospital = client["hospital"]
        indices = json.loads(Path(client["manifest"]).read_text())
        if len(indices) != client["sample_count"]:
            raise ValueError(f"Partition size mismatch for Hospital {hospital}")
        for index in indices:
            if index in owners:
                raise ValueError("Hospital partitions overlap")
            owners[index] = hospital
        counts[hospital] = len(indices)
    if sorted(owners) != list(range(len(owners))) or sorted(counts) != list(HOSPITALS):
        raise ValueError("Expected three hospitals and contiguous training indices")

    with ExitStack() as files:
        source = files.enter_context(train.open(newline="", encoding="utf-8"))
        reader = csv.reader(source)
        header = next(reader)
        writers = {
            hospital: csv.writer(files.enter_context(
                (directory / f"{hospital}.csv").open("w", newline="", encoding="utf-8")))
            for hospital in HOSPITALS
        }
        for writer in writers.values():
            writer.writerow(header)
        rows = 0
        for index, row in enumerate(reader):
            writers[owners[index]].writerow(row)
            rows += 1
        if rows != len(owners):
            raise ValueError("Partition manifest does not cover the training CSV")
    return validation, target, counts, hashes


def run_worker(args):
    import numpy as np
    import tensorflow as tf
    from flwr.client import NumPyClient, start_client
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
    from flwr.server import ServerConfig, start_server
    from flwr.server.strategy import FedAvg

    from federated.model import build_model, dataset
    from scripts.train_centralized_fnn import evaluate, load_split

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    certificate = args.certificate.read_bytes() if args.certificate else None
    if args.role == "client":
        import pandas as pd
        frame = pd.read_csv(args.data)
        labels = frame.pop(args.target).to_numpy(dtype=np.float32)
        features = frame.to_numpy(dtype=np.float32)
        hospital = args.hospital

        class HospitalClient(NumPyClient):
            def fit(self, parameters, config):
                tf.keras.backend.clear_session()
                model = build_model(features.shape[1], args.seed + 3 * config["round"] + HOSPITALS.index(hospital))
                model.set_weights(parameters)
                result = model.fit(dataset(features, labels, 256, training=True, seed=args.seed),
                                   epochs=1, shuffle=False, verbose=0)
                loss = float(result.history["loss"][-1])
                weights = model.get_weights()
                if not np.isfinite(loss) or not all(np.isfinite(array).all() for array in weights):
                    raise ValueError("Nonfinite model update")
                return weights, len(labels), {"hospital": hospital, "loss": loss}

        start_client(server_address=f"{HOST}:{args.port}", insecure=certificate is None,
                     root_certificates=certificate, client=HospitalClient().to_client(),
                     max_retries=5, max_wait_time=60)
        return

    vx, vy, features = load_split(args.data, args.target)
    model = build_model(len(features), args.seed)
    weight_schema = [(array.shape, array.dtype) for array in model.get_weights()]
    history = []

    class MeasuredFedAvg(FedAvg):
        def aggregate_fit(self, server_round, results, failures):
            for _, response in results:
                if set(response.metrics) != {"hospital", "loss"}:
                    raise ValueError("Unexpected fields in a hospital update")
                arrays = parameters_to_ndarrays(response.parameters)
                if ([(array.shape, array.dtype) for array in arrays] != weight_schema
                        or not all(np.isfinite(array).all() for array in arrays)):
                    raise ValueError("Hospital update does not match the model weight schema")
            clients = sorted(
                [{"hospital": response.metrics["hospital"], "samples": response.num_examples,
                  "loss": response.metrics["loss"]} for _, response in results],
                key=lambda row: row["hospital"],
            )
            if failures or [row["hospital"] for row in clients] != list(HOSPITALS):
                raise RuntimeError(f"Round {server_round}: expected all three hospital updates")
            parameters, metrics = super().aggregate_fit(
                server_round, sorted(results, key=lambda pair: pair[1].metrics["hospital"]), failures)
            model.set_weights(parameters_to_ndarrays(parameters))
            history.append({"round": server_round, "clients": clients, "updates_checked": len(clients),
                            "validation": evaluate(model, vx, vy)})
            return parameters, metrics

    strategy = MeasuredFedAvg(
        min_fit_clients=3, min_available_clients=3, fraction_evaluate=0,
        accept_failures=False, initial_parameters=ndarrays_to_parameters(model.get_weights()),
        on_fit_config_fn=lambda number: {"round": number},
    )
    certificates = (certificate, certificate, args.key.read_bytes()) if certificate else None
    start_server(server_address=f"{HOST}:{args.port}", strategy=strategy, certificates=certificates,
                 config=ServerConfig(num_rounds=args.rounds, round_timeout=120))
    if len(history) != args.rounds:
        raise RuntimeError("Missing completed rounds")
    write_json(args.output, history)


async def forward(reader, writer, counters, direction):
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()
        counters[direction] += len(chunk)
    if writer.can_write_eof():
        writer.write_eof()


async def measured_link(destination, counters, links):
    async def connect(client_reader, client_writer):
        server_writer = None
        try:
            server_reader, server_writer = await asyncio.open_connection(HOST, destination)
            await asyncio.gather(
                forward(client_reader, server_writer, counters, "upload_bytes"),
                forward(server_reader, client_writer, counters, "download_bytes"),
            )
        finally:
            for writer in (client_writer, server_writer):
                if writer is not None:
                    writer.close()
                    await writer.wait_closed()

    def track(reader, writer):
        links.append(asyncio.create_task(connect(reader, writer)))

    return await asyncio.start_server(track, HOST, 0)


def start_worker(role, port, data, target, seed, rounds, log, **options):
    command = [sys.executable, "-m", "scripts.run_network_fedavg", "worker", role,
               "--port", str(port), "--data", str(data), "--target", target,
               "--seed", str(seed), "--rounds", str(rounds)]
    for name, value in options.items():
        command.extend((f"--{name}", str(value)))
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "TF_CPP_MIN_LOG_LEVEL": "2", "TF_ENABLE_ONEDNN_OPTS": "0"}
    with log.open("w", encoding="utf-8") as stream:
        return subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)


async def run_network(task, seed, rounds, output, partitions, validation, target, counts, hashes, tls):
    output.mkdir(parents=True)
    with socket.socket() as reservation:
        reservation.bind((HOST, 0))
        server_port = reservation.getsockname()[1]
    started = time.monotonic()
    deadline = started + 300
    traffic = {name: {"upload_bytes": 0, "download_bytes": 0} for name in HOSPITALS}
    links = []
    proxies = []
    workers = {}
    certificate_options = {}
    key_options = {}
    tls_validation = None
    if tls:
        certificate, key = create_local_certificate(partitions)
        certificate_options = {"certificate": certificate}
        key_options = {"key": key}
    try:
        workers["server"] = start_worker("server", server_port, validation, target, seed, rounds,
                                         output / "server.log", output=output / "rounds.json",
                                         **certificate_options, **key_options)
        while True:
            if workers["server"].poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Server did not start. See {output / 'server.log'}")
            try:
                _, probe = await asyncio.open_connection(HOST, server_port)
            except ConnectionRefusedError:
                await asyncio.sleep(0.25)
            else:
                probe.close()
                await probe.wait_closed()
                break

        if tls:
            tls_validation = await asyncio.wait_for(verify_tls(server_port, certificate), 15)
        for hospital in HOSPITALS:
            proxy = await measured_link(server_port, traffic[hospital], links)
            proxies.append(proxy)
            port = proxy.sockets[0].getsockname()[1]
            workers[hospital] = start_worker("client", port, partitions / f"{hospital}.csv", target,
                                             seed, rounds, output / f"{hospital}.log", hospital=hospital,
                                             **certificate_options)

        while any(worker.poll() is None for worker in workers.values()):
            failed = [name for name, worker in workers.items() if worker.poll() not in (0, None)]
            if failed or time.monotonic() > deadline:
                raise RuntimeError(f"Network run failed or timed out. Inspect logs in {output}. Failed: {failed}")
            await asyncio.sleep(0.25)
        if any(worker.returncode != 0 for worker in workers.values()):
            raise RuntimeError(f"Worker failed. Inspect logs in {output}")
        await asyncio.wait_for(asyncio.gather(*links), timeout=10)
    finally:
        for proxy in proxies:
            proxy.close()
        await asyncio.gather(*(proxy.wait_closed() for proxy in proxies))
        for link in links:
            if not link.done():
                link.cancel()
        await asyncio.gather(*links, return_exceptions=True)
        for worker in workers.values():
            if worker.poll() is None:
                worker.kill()
            worker.wait()

    history = json.loads((output / "rounds.json").read_text())
    for entry in history:
        if {row["hospital"]: row["samples"] for row in entry["clients"]} != counts:
            raise RuntimeError("Reported sample counts do not match the hospital manifests")
    if any(min(directions.values()) <= 0 for directions in traffic.values()):
        raise RuntimeError("Expected traffic in both directions for each hospital")
    result = {
        "task": task, "seed": seed, "rounds": rounds, "data_sha256": hashes,
        "worker_pids": {name: worker.pid for name, worker in workers.items()},
        "training_rows": counts, "traffic": traffic,
        "total_tcp_payload_bytes": sum(sum(direction.values()) for direction in traffic.values()),
        "measurement": "Bytes forwarded once per direction per client connection, including HTTP/2 and gRPC framing",
        "transport_security": "server-authenticated TLS" if tls else "unencrypted gRPC",
        "tls_validation": tls_validation,
        "uplink_audit": {"fit_replies_checked": sum(entry["updates_checked"] for entry in history),
                         "fields": ["model weights", "training sample count", "hospital ID", "training loss"],
                         "weight_shapes_dtypes_and_finite_values_checked": True},
        "versions": {name: version(name) for name in ("flwr", "grpcio", "tensorflow", "keras")},
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "final_validation": history[-1]["validation"], "test_evaluated": False,
    }
    write_json(output / "result.json", result)
    print(f"{task} seed {seed}: {result['total_tcp_payload_bytes']:,} TCP payload bytes", flush=True)
    return result


async def campaign(args):
    tasks = list(TASKS) if args.task == "all" else [args.task]
    args.output.mkdir(parents=True)
    summary = {}
    for task in tasks:
        with tempfile.TemporaryDirectory(prefix="flower-partitions-") as directory:
            partitions = Path(directory)
            validation, target, counts, hashes = prepare(task, partitions)
            results = []
            for seed in args.seeds:
                results.append(await run_network(task, seed, args.rounds, args.output / task / f"seed_{seed}",
                                                 partitions, validation, target, counts, hashes, args.tls))
        summary[task] = {}
        for key in ("roc_auc", "average_precision", "binary_crossentropy"):
            values = [result["final_validation"][key] for result in results]
            summary[task][key] = {"values": values, "mean": statistics.mean(values),
                                  "sample_sd": statistics.stdev(values) if len(values) > 1 else None}
        summary[task]["tcp_payload_bytes"] = [result["total_tcp_payload_bytes"] for result in results]
        write_json(args.output / "summary.json", {"seeds": args.seeds, "rounds": args.rounds, "tasks": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--task", choices=["all", *TASKS], default="all")
    run.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    run.add_argument("--rounds", type=int, default=2)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--tls", action="store_true", help="Use an ephemeral loopback test certificate")
    worker = commands.add_parser("worker")
    worker.add_argument("role", choices=["server", "client"])
    worker.add_argument("--port", type=int, required=True)
    worker.add_argument("--data", type=Path, required=True)
    worker.add_argument("--target", required=True)
    worker.add_argument("--seed", type=int, required=True)
    worker.add_argument("--rounds", type=int, required=True)
    worker.add_argument("--hospital", choices=list(HOSPITALS))
    worker.add_argument("--output", type=Path)
    worker.add_argument("--certificate", type=Path)
    worker.add_argument("--key", type=Path)
    args = parser.parse_args()
    if args.command == "worker":
        run_worker(args)
        return
    if args.rounds < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or args.output.exists():
        parser.error("Choose positive rounds, distinct nonnegative seeds and a new output directory")
    asyncio.run(campaign(args))


if __name__ == "__main__":
    main()
