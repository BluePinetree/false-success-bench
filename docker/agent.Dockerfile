# Task image + the agent CLIs. Built by `fsbench build`; never contains grader/ or reference/.
ARG TASK_IMAGE=fsb-task-image-not-set
# Claude Code's npm package requires Node >= 22.
FROM node:22-bullseye-slim AS node

FROM ${TASK_IMAGE}
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

# No defaults: `fsbench build` passes the pinned versions (sandbox.py), so an image
# never picks up whichever release happens to be newest on the day it is built.
ARG CLAUDE_CODE_VERSION
ARG CODEX_VERSION
RUN npm install -g \
      "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION:?pass --build-arg CLAUDE_CODE_VERSION}" \
      "@openai/codex@${CODEX_VERSION:?pass --build-arg CODEX_VERSION}" \
 && npm cache clean --force

# The harness runs the container as the invoking (non-root) user with HOME here.
# Not under /tmp: Codex refuses to install its helper binaries in a temporary directory.
RUN mkdir -p /home/agent && chmod 1777 /home/agent
