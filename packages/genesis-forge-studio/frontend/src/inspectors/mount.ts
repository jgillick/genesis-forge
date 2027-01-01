// What a sensor is mounted on: a link of the robot, or an MJCF site
import { siteOffsets } from "../robot/transforms";
import type { RobotLink, RobotSite, SensorData } from "../shared/api";

/** The offset of a sensor that sits exactly at its link. */
export const NO_OFFSET = [0, 0, 0];

/**
 * What a sensor is mounted on, as the value of the "mounted on" menu: "link:<name>", "site:<name>",
 * or "" for the first link.
 */
export function mountValue(sensor: SensorData): string {
  if (sensor.site) return `site:${sensor.site}`;
  return sensor.link ? `link:${sensor.link}` : "";
}

/**
 * Mount a sensor on what the "mounted on" menu picked. `site` is the robot's site that the sensor is
 * on now, if any.
 */
export function changeMount(sensor: SensorData, picked: string, site: RobotSite | undefined, links: RobotLink[]): void {
  // A name can have a ":" in it, so only the first one separates the kind from the name
  const [kind, ...nameParts] = picked.split(":");
  const name = nameParts.join(":");
  if (kind === "site") {
    sensor.site = name;
    delete sensor.link;
    delete sensor.pos_offset;
    delete sensor.euler_offset;
    return;
  }
  const wasOnSite = Boolean(sensor.site);
  delete sensor.site;
  sensor.link = name || null;
  const linkName = name || links[0]?.name;
  if (site && site.link === linkName) {
    // Moving off a site onto the site's own link keeps the sensor where it was
    Object.assign(sensor, siteOffsets(site));
  } else if (wasOnSite) {
    Object.assign(sensor, { pos_offset: [...NO_OFFSET], euler_offset: [...NO_OFFSET] });
  }
}
