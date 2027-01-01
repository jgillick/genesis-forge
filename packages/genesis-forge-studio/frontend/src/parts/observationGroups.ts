// Which observations the policy sees, and which ones only training uses
import type { ManagerData, Registry, SpecData } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { managerType } from "../shared/managers";

/** The group that rsl_rl gives the policy when nothing else says. */
const POLICY_GROUP = "policy";

/** The observation group a manager fills. */
export const getObservationGroup = (manager: ManagerData): string => String(manager.args.name ?? POLICY_GROUP);

/** The observation groups that the spec's managers fill. */
const getFilledGroups = (spec: SpecData, registry: Registry | null): string[] =>
  spec.managers.filter((manager) => managerType(registry, manager) === "observation").map(getObservationGroup);

/** The training library's lists of groups, like the ones for the actor and the critic. */
function getGroupLists(spec: SpecData): Record<string, unknown> {
  const cfg = spec.training?.cfg;
  return isPlainObject(cfg) && isPlainObject(cfg.obs_groups) ? cfg.obs_groups : {};
}

function setGroupLists(draft: SpecData, lists: Record<string, unknown>) {
  const cfg = isPlainObject(draft.training?.cfg) ? draft.training.cfg : {};
  draft.training = { ...draft.training, cfg: { ...cfg, obs_groups: lists } };
}

/** The names of the observation groups that the policy sees. The others are only used in training. */
export function getPolicyGroups(spec: SpecData, registry: Registry | null): string[] {
  const { actor } = getGroupLists(spec);
  const isSet = Array.isArray(actor);
  if (isSet) return actor.map(String);
  // Without a list, rsl_rl looks for a group named "actor" before it uses "policy"
  return getFilledGroups(spec, registry).includes("actor") ? ["actor"] : [POLICY_GROUP];
}

/** Lets training use a new group of observations, next to the ones the policy sees. */
export function addTrainingGroup(draft: SpecData, registry: Registry | null, group: string) {
  const lists = getGroupLists(draft);
  const actor = getPolicyGroups(draft, registry);
  const critic = Array.isArray(lists.critic) ? lists.critic : actor;
  setGroupLists(draft, { ...lists, actor, critic: critic.includes(group) ? critic : [...critic, group] });
}

/** Takes a group out of training once no manager fills it. rsl_rl won't start with a group that's missing. */
export function removeUnfilledGroup(draft: SpecData, registry: Registry | null, group: string) {
  const isFilled = getFilledGroups(draft, registry).includes(group);
  const policyGroups = getPolicyGroups(draft, registry);
  const isOnlyPolicyGroup = policyGroups.every((name) => name === group);
  // The policy always needs a group, and the next observation you add fills this one again
  if (isFilled || isOnlyPolicyGroup) return;

  const lists = Object.entries(getGroupLists(draft));
  const isListed = lists.some(([, groups]) => Array.isArray(groups) && groups.includes(group));
  if (!isListed) return;
  const kept = lists.map(([name, groups]) => {
    const isList = Array.isArray(groups);
    if (!isList) return [name, groups];
    const others = groups.filter((other) => other !== group);
    // rsl_rl doesn't take an empty list, so fall back to what the policy sees
    return [name, others.length ? others : policyGroups.filter((other) => other !== group)];
  });
  setGroupLists(draft, Object.fromEntries(kept));
}
