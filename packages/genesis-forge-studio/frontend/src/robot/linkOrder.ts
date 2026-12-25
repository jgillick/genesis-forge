import type { RobotLink } from "../shared/api";

/** The links in tree order, each with its depth. */
export function linksInTreeOrder(links: RobotLink[]): { link: RobotLink; depth: number }[] {
  const ordered: { link: RobotLink; depth: number }[] = [];
  const addChildren = (parentIndex: number, depth: number) => {
    const children = links.filter((link) => link.parent === parentIndex);
    for (const link of children) {
      ordered.push({ link, depth });
      addChildren(link.index, depth + 1);
    }
  };
  // The root link's parent is -1
  addChildren(-1, 0);
  return ordered;
}
