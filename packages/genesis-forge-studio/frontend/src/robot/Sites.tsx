import { Html } from "@react-three/drei";
import { useMemo, useState } from "react";
import * as THREE from "three";
import type { Selection } from "../builder/selection";
import type { RobotPreview, RobotSite } from "../shared/api";
import { ACCENT_COLOR, SITE_COLOR, UNUSABLE_SITE_COLOR } from "./colors";
import { siteMatrix } from "./transforms";

interface SitesProps {
  preview: RobotPreview;
  selected: string | null;
  onSelect: (selection: Selection) => void;
}

/** The robot's MJCF sites, as small diamonds. Clicking a site offers to put a sensor on it. */
export function Sites({ preview, selected, onSelect }: SitesProps) {
  const links = useMemo(() => new Map(preview.links.map((link) => [link.name, link])), [preview]);
  const [hovered, setHovered] = useState<string | null>(null);
  return (
    <>
      {preview.sites.map((site) => {
        const matrix = siteMatrix(links, site);
        if (!matrix) return null;
        const position = new THREE.Vector3().setFromMatrixPosition(matrix);
        const isSelected = site.name === selected;
        return (
          <group key={site.name} position={position}>
            <mesh
              onClick={(event) => {
                event.stopPropagation();
                onSelect({ kind: "site", name: site.name });
              }}
              onPointerOver={(event) => {
                event.stopPropagation();
                setHovered(site.name);
              }}
              onPointerOut={() => setHovered(null)}
            >
              <octahedronGeometry args={[isSelected ? 0.011 : 0.008]} />
              <meshStandardMaterial color={siteColor(site, isSelected)} />
            </mesh>
            {(isSelected || hovered === site.name) && (
              <Html position={[0, 0, 0.03]} center className="sensor-label">
                {site.name}
              </Html>
            )}
          </group>
        );
      })}
    </>
  );
}

/** A site's color. A site that can't take a sensor is gray. */
function siteColor(site: RobotSite, isSelected: boolean): string {
  if (isSelected) return ACCENT_COLOR;
  return site.problem ? UNUSABLE_SITE_COLOR : SITE_COLOR;
}
