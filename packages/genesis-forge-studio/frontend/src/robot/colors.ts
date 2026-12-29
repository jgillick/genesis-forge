// The colors of the 3D view
import * as THREE from "three";

// Dark mode's accent, in light mode too: a glow in the darker one looks red
export const ACCENT_COLOR = "#ff8b4d";
export const SENSOR_COLOR = "#2f7fd9";
export const SITE_COLOR = "#8a5cd6";
export const UNUSABLE_SITE_COLOR = "#94a2b0";
// Glow added to a link or an object, on top of its own color
export const HOVER_GLOW = new THREE.Color(ACCENT_COLOR).multiplyScalar(0.25);
export const SELECTED_GLOW = new THREE.Color(ACCENT_COLOR).multiplyScalar(0.55);
export const NO_GLOW = new THREE.Color(0, 0, 0);
