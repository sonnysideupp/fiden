# fiden in a container, mainly for a review server the whole team shares:
#
#   docker build -t fiden .
#   docker run --rm -v "$PWD:/work" fiden reviewers add "Ana Li"     # prints Ana's key once
#   docker run -d -p 8765:8765 -v "$PWD:/work" fiden                 # review server, sign-in required
#
# /work is your project (fiden.toml, traces, tests); everything fiden writes stays there.
# Commands that import your agent (optimize, gate, eval) need its dependencies too: build your own
# image FROM this one and install them.
FROM python:3.15-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /bin/uv
WORKDIR /src
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv build --wheel --out-dir /dist

FROM python:3.15-slim
COPY --from=build /dist /dist
RUN pip install --no-cache-dir /dist/*.whl && rm -rf /dist \
    && useradd --create-home --uid 1000 fiden
USER fiden
WORKDIR /work
EXPOSE 8765
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["fiden"]
CMD ["review", "--host", "0.0.0.0", "--port", "8765", "--no-browser"]
