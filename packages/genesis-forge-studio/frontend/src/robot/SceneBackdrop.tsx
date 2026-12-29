import { Grid } from "@react-three/drei";

const FALLBACK_BACKGROUND = "#e8edf1";

/** The 3D view's background, lights and ground grid. */
export function SceneBackdrop() {
  return (
    <>
      <color attach="background" args={[backgroundColor()]} />
      <hemisphereLight args={["#ffffff", "#7f8a95", 1.4]} />
      <directionalLight position={[2, -3, 5]} intensity={1.6} />
      {/* Turned to lie on the ground, since the grid is drawn y-up */}
      <Grid
        rotation={[Math.PI / 2, 0, 0]}
        args={[10, 10]}
        cellSize={0.1}
        sectionSize={1}
        cellColor="#94a2b0"
        sectionColor="#5b6774"
        fadeDistance={8}
        infiniteGrid
      />
      <axesHelper args={[0.25]} />
    </>
  );
}

/** The page's background color, so the 3D view follows the light or dark theme. */
function backgroundColor(): string {
  const pageStyle = getComputedStyle(document.documentElement);
  return pageStyle.getPropertyValue("--surface-2").trim() || FALLBACK_BACKGROUND;
}
