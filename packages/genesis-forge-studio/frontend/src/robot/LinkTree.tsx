import { Fragment } from "react";
import { useBuilder } from "../builder/BuilderContext";
import type { RobotPreview } from "../shared/api";
import { linksInTreeOrder } from "./linkOrder";

// How far each link is indented in the list of links, by its depth in the tree
const LINK_INDENT_PX = 10;
const LINK_INDENT_PER_LEVEL_PX = 14;

interface LinkTreeProps {
  preview: RobotPreview;
  hidden: Set<string>;
  /** Links to mark, like the ones a contact manager watches */
  highlight: string[];
  onToggleHidden: (link: string) => void;
}

/** The robot's links as an indented list, each followed by the sites on it. */
export function LinkTree({ preview, hidden, highlight, onToggleHidden }: LinkTreeProps) {
  const { selection, select } = useBuilder();
  const selectedLink = selection?.kind === "link" ? selection.name : null;
  const selectedSite = selection?.kind === "site" ? selection.name : null;
  const indent = (depth: number) => ({ paddingLeft: LINK_INDENT_PX + depth * LINK_INDENT_PER_LEVEL_PX });
  return (
    <ul className="link-tree">
      {linksInTreeOrder(preview.links).map(({ link, depth }) => {
        const isSelected = link.name === selectedLink;
        const isHidden = hidden.has(link.name);
        const sites = preview.sites.filter((site) => site.link === link.name);
        return (
          <Fragment key={link.name}>
            <li className={isHidden ? "hidden-link" : ""}>
              <button
                className={isSelected ? "selected" : ""}
                aria-current={isSelected}
                style={indent(depth)}
                onClick={() => select({ kind: "link", name: link.name })}
              >
                {link.name}
                {highlight.includes(link.name) && (
                  <span
                    className="dot status-running"
                    role="img"
                    aria-label="Matched by what you're editing, or watched for contact"
                    title="Matched by what you're editing, or watched for contact"
                  />
                )}
              </button>
              <button
                className="link-visibility"
                aria-label={`${isHidden ? "Show" : "Hide"} ${link.name}`}
                onClick={() => onToggleHidden(link.name)}
              >
                {isHidden ? "show" : "hide"}
              </button>
            </li>
            {sites.map((site) => (
              <li key={site.name}>
                <button
                  className={site.name === selectedSite ? "selected" : ""}
                  aria-current={site.name === selectedSite}
                  style={indent(depth + 1)}
                  onClick={() => select({ kind: "site", name: site.name })}
                >
                  ◆ {site.name}
                </button>
              </li>
            ))}
          </Fragment>
        );
      })}
    </ul>
  );
}
