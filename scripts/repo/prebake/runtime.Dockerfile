FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libcurl4t64 && rm -rf /var/lib/apt/lists/*
COPY llama-server /usr/local/bin/llama-server
COPY LICENSE-* SOURCES /usr/share/doc/aiah-runtime/
ENTRYPOINT ["/usr/local/bin/llama-server"]
