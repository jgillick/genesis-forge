import type { ManagerData } from "../shared/api";
import { nameMatches } from "../shared/names";
import { stringsIn } from "./highlightedLinks";

// The most link names to write out over the 3D view. The tooltip always lists them all.
const MAX_LINKS_LISTED = 6;

/** Says over the robot which links a contact manager watches. Those links are tinted there too. */
export function ContactLinks({ manager, links }: { manager: ManagerData; links: string[] }) {
  const linkNames = manager.args.link_names;
  // Without link names, a contact manager watches every link
  const patterns = linkNames == null ? null : stringsIn(linkNames);
  const watched = patterns ? links.filter((name) => patterns.some((pattern) => nameMatches(pattern, name))) : links;
  const canListAll = watched.length > 0 && watched.length <= MAX_LINKS_LISTED;
  return (
    <div className="contact-links" title={watched.join(", ")}>
      <strong>{manager.id}</strong>{" "}
      {patterns ? (
        <>
          watches {watched.length} link{watched.length === 1 ? "" : "s"}
          {canListAll && <span className="mono">: {watched.join(", ")}</span>}
          {!watched.length && <span className="bad">. Its link names match none of the robot's.</span>}
        </>
      ) : (
        "watches every link"
      )}
    </div>
  );
}
