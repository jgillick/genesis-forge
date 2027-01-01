import { useBuilder } from "../builder/BuilderContext";
import { Row } from "../forms/Row";
import { JointSlider } from "../robot/JointSlider";
import { movableJoints } from "../robot/pose";
import type { SensorData } from "../shared/api";
import { CrossIcon } from "../shared/CrossIcon";
import { formatVector } from "./formatVector";
import { SensorAdds } from "./SensorAdds";
import { SensorList } from "./SensorList";

const formatLimit = (limit: number | null) => (limit === null ? "∞" : limit.toFixed(3));

/** A link's place in the robot, its joints, and the sites and sensors on it. */
export function LinkInspector({ name }: { name: string }) {
  const { spec, preview, select } = useBuilder();
  const link = preview?.links.find((candidate) => candidate.name === name);
  if (!link || !preview) return <p className="muted inspector-empty">Loading the robot…</p>;
  const parent = preview.links.find((candidate) => candidate.index === link.parent);
  const children = preview.links.filter((candidate) => candidate.parent === link.index);
  const joints = preview.joints.filter((joint) => joint.link === name);
  const poseJoints = movableJoints(preview).filter((joint) => joint.link === name);
  const sites = preview.sites.filter((site) => site.link === name);
  // A sensor on one of the link's sites is on the link too
  const isOnThisLink = (sensor: SensorData) =>
    sensor.site ? sites.some((site) => site.name === sensor.site) : sensor.link === name;
  const sensors = Object.entries(spec.scene.sensors ?? {}).filter(([, sensor]) => isOnThisLink(sensor));

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">link</span>
        <h2>{name}</h2>
        <button
          className="icon-button inspector-close"
          aria-label="Close"
          title="Close (Esc)"
          onClick={() => select(null)}
        >
          <CrossIcon />
        </button>
      </header>
      <Row label="parent">
        {parent ? (
          <button className="linkish" onClick={() => select({ kind: "link", name: parent.name })}>
            {parent.name}
          </button>
        ) : (
          <span className="muted">the root</span>
        )}
      </Row>
      {children.length > 0 && (
        <Row label="children">
          {children.map((child) => (
            <button key={child.name} className="linkish" onClick={() => select({ kind: "link", name: child.name })}>
              {child.name}
            </button>
          ))}
        </Row>
      )}
      <Row label="position">
        <span className="mono">{formatVector(link.pos)}</span>
      </Row>
      {joints.map((joint) => (
        <Row key={joint.name} label="joint">
          <span className="mono">{joint.name}</span>{" "}
          <span className="muted">
            {joint.type}, dof {joint.dofs.join(", ")}
            {joint.limits.length === 1 && ` · ${formatLimit(joint.limits[0][0])} to ${formatLimit(joint.limits[0][1])}`}
          </span>
        </Row>
      ))}
      {poseJoints.length > 0 && (
        <>
          <h4>Pose</h4>
          <div className="joint-sliders">
            {poseJoints.map((joint) => (
              <JointSlider key={joint.name} joint={joint} />
            ))}
          </div>
          <p className="muted small">Save the whole pose from Pose, over the 3D view.</p>
        </>
      )}
      {sites.length > 0 && (
        <>
          <h4>Sites</h4>
          {sites.map((site) => (
            <button key={site.name} className="linkish block" onClick={() => select({ kind: "site", name: site.name })}>
              {site.name}
            </button>
          ))}
        </>
      )}
      <h4>Sensors</h4>
      <SensorList sensors={sensors} />
      <SensorAdds mount={{ link: name }} />
    </div>
  );
}
