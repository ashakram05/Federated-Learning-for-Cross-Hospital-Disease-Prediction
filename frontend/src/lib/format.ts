const intFmt = new Intl.NumberFormat("en-US");

export const fmtInt = (n: number) => intFmt.format(n);
export const fmtMetric = (n: number, digits = 3) => n.toFixed(digits);
export const fmtPct = (part: number, whole: number) => (whole === 0 ? "0%" : `${((part / whole) * 100).toFixed(part / whole < 0.01 ? 2 : 1)}%`);

/** Integer bytes stay exact; the KiB conversion is labelled. */
export const fmtBytes = (n: number) => `${intFmt.format(n)} bytes (${(n / 1024).toFixed(2)} KiB)`;

export const fmtSeed = (n: number | null) => (n === null ? "—" : String(n));
