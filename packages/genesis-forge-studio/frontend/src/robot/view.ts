// The 3D view's camera, as the rest of the builder uses it

/** A camera as the spec places it: where it is, what it looks at, and its picture. */
export interface CameraPlacement {
  pos: number[];
  lookat: number[];
  /** Vertical, in degrees */
  fov: number;
  res: number[];
}

/** What the rest of the builder can do with the 3D view's camera. */
export interface ViewHandle {
  /** Look from where the spec's camera is, and frame what that camera records */
  lookThrough: (camera: CameraPlacement) => void;
  /** Where the view is looking from and at, now */
  current: () => { pos: number[]; lookat: number[] };
}
