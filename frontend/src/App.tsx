import { useEffect, useRef } from "react";
import { Shell } from "./components/Shell";
import { Coordinator } from "./pages/Coordinator";
import { HospitalPage } from "./pages/Hospital";
import { Monitor } from "./pages/Monitor";
import { Overview } from "./pages/Overview";
import { Results } from "./pages/Results";
import { Setup } from "./pages/Setup";
import { AppStateProvider, useApp, type Page } from "./lib/state";

const TITLES: Record<Page, string> = {
  overview: "Project Overview",
  coordinator: "Coordinator Console",
  setup: "Experiment Setup",
  monitor: "Training Monitor",
  hospital: "Hospital Workspace",
  results: "Results & Reports",
};

function Router() {
  const { page, section } = useApp();
  const firstLoad = useRef(true);
  useEffect(() => {
    document.title = `${TITLES[page]} · CareFL`;
    // After in-app navigation, move focus to the new screen for keyboard and
    // screen-reader users. On first load, leave focus alone so the skip link comes first.
    if (firstLoad.current) {
      firstLoad.current = false;
      return;
    }
    if (!section) {
      window.scrollTo(0, 0);
      document.getElementById("main")?.focus({ preventScroll: true });
    }
  }, [page, section]);
  if (page === "overview") return <Overview />;
  return (
    <Shell>
      {page === "coordinator" && <Coordinator />}
      {page === "setup" && <Setup />}
      {page === "monitor" && <Monitor />}
      {page === "hospital" && <HospitalPage />}
      {page === "results" && <Results />}
    </Shell>
  );
}

export function App() {
  return (
    <AppStateProvider>
      <Router />
    </AppStateProvider>
  );
}
