import { useBuilder } from "../builder/BuilderContext";
import { Row } from "../forms/Row";
import { siteOffsets } from "../robot/transforms";
import { CrossIcon } from "../shared/CrossIcon";
import { formatVector } from "./formatVector";
import { SensorAdds } from "./SensorAdds";
import { SensorList } from "./SensorList";

/** Where an MJCF site is, and the sensors on it. */
export function SiteInspector({ name }: { name: string }) {
  const { spec, preview, select } = useBuilder();
  if (!preview) return <p className="muted inspector-empty">Loading the robot…</p>;
  const site = preview.sites.find((candidate) => candidate.name === name);
  if (!site) return <p className="muted inspector-empty">The robot has no site '{name}' any more.</p>;
  const sensors = Object.entries(spec.scene.sensors ?? {}).filter(([, sensor]) => sensor.site === name);
  const { euler_offset: angles } = siteOffsets(site);
  const link = preview.links.find((candidate) => candidate.name === site.link);

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">site</span>
        <h2>{name}</h2>
        <button
          className="icon-button inspector-close"
          aria-label="Close"
          title="Close (Esc)"
          onClick={() => select(null)}
        >
          <CrossIcon />
        </button>
        <p className="doc">A point the robot's model marks on a link. A sensor added here sits exactly where it is.</p>
      </header>
      <Row label="link">
        {link ? (
          <button className="linkish" onClick={() => select({ kind: "link", name: link.name })}>
            {link.name}
          </button>
        ) : (
          <span className="muted">{site.link ?? "unnamed"}</span>
        )}
      </Row>
      <Row label="position" hint="Metres, from the link's origin">
        <span className="mono">{formatVector(site.pos)}</span>
      </Row>
      <Row label="rotation" hint="Degrees: roll, pitch, yaw">
        <span className="mono">{angles.join(", ")}</span>
      </Row>
      <h4>Sensors</h4>
      {site.problem ? (
        <p className="bad small">{site.problem}</p>
      ) : (
        <>
          <SensorList sensors={sensors} />
          <SensorAdds mount={{ site: name }} />
        </>
      )}
    </div>
  );
}
