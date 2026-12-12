import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const currentDir = dirname(fileURLToPath(import.meta.url));

// Keep skill documents beside their related MCP servers, with friendly skill names for agents.
const skillPaths = {
  "order-support": resolve(currentDir, "../mcp-server/order-server/SKILL.md"),
  "product-search": resolve(currentDir, "../mcp-server/product-server/SKILL.md"),
};

export async function loadSkill(skillName) {
  const skillPath = skillPaths[skillName];
  if (!skillPath) {
    throw new Error(`Unknown agent skill: ${skillName}`);
  }

  return readFile(skillPath, "utf8");
}

export async function loadSkills(skillNames) {
  const skills = await Promise.all(
    skillNames.map(async (name) => {
      const content = await loadSkill(name);
      return `## ${name}\n\n${content.trim()}`;
    }),
  );

  return skills.join("\n\n");
}
