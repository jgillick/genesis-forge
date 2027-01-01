import { useBuilder } from "../builder/BuilderContext";
import { Problems } from "../forms/Problems";
import { Row } from "../forms/Row";
import type { SensorData } from "../shared/api";
import { changeMount, mountValue } from "./mount";
import { useEditSensor } from "./useEditSensor";

// How far a quaternion's w can be from 1 or -1 and still mean no rotation
const NO_ROTATION_TOLERANCE = 1e-6;

interface MountPickerProps {
  name: string;
  sensor: SensorData;
}

/** Picks the link or the site a sensor is mounted on. */
export function MountPicker({ name, sensor }: MountPickerProps) {
  const { preview } = useBuilder();
  const editSensor = useEditSensor(name);
  const links = preview?.links ?? [];
  const sites = preview?.sites ?? [];
  const site = sites.find((candidate) => candidate.name === sensor.site);
  const mount = mountValue(sensor);
  const linkIsMissing = Boolean(sensor.link) && !links.some((link) => link.name === sensor.link);
  // Genesis applies an IMU's euler_offset in the world's frame, not the link's, so an IMU on a
  // turned site reads wrong. A quaternion whose w is 1 or -1 is no rotation.
  const siteIsTurned = site !== undefined && Math.abs(Math.abs(site.quat[0]) - 1) > NO_ROTATION_TOLERANCE;

  return (
    <Row
      label="mounted on"
      path={`scene.sensors.${name}.${sensor.site ? "site" : "link"}`}
      hint="A link, at an offset you set, or a site the robot's model marks"
    >
      <select
        className="input"
        aria-label="Mounted on"
        value={mount}
        onChange={(event) => editSensor((draftSensor) => changeMount(draftSensor, event.target.value, site, links))}
      >
        <optgroup label="Links">
          {/* Offered only while no link is set, because the list below has the first link too */}
          {(!mount || !links.length) && <option value="">the first link{links[0] ? ` (${links[0].name})` : ""}</option>}
          {links.map((link) => (
            <option key={link.name} value={`link:${link.name}`}>
              {link.name}
            </option>
          ))}
          {linkIsMissing && <option value={mount}>{sensor.link}</option>}
        </optgroup>
        {(sites.length > 0 || sensor.site) && (
          <optgroup label="Sites">
            {sites.map((option) => (
              <option
                key={option.name}
                value={`site:${option.name}`}
                disabled={!!option.problem}
                title={option.problem ?? undefined}
              >
                {option.name} (on {option.link ?? "an unnamed link"})
              </option>
            ))}
            {sensor.site && !site && <option value={mount}>{sensor.site}</option>}
          </optgroup>
        )}
      </select>
      {preview && sensor.site && !site && <p className="bad small">The robot has no site '{sensor.site}'.</p>}
      {sensor.type === "IMU" && siteIsTurned && (
        <p className="bad small">
          This site is turned on its link, and Genesis turns an IMU's readings in the world's frame rather than the
          link's, so they're wrong once the robot turns. Give the IMU a body of its own in the model instead.
        </p>
      )}
      <Problems path={`scene.sensors.${name}.link`} />
      <Problems path={`scene.sensors.${name}.site`} />
    </Row>
  );
}
