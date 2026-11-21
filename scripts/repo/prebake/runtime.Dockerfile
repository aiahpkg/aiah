FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 libcurl4t64 && rm -rf /var/lib/apt/lists/*
COPY llama-server /usr/local/bin/llama-server
# Keep the server and its Ubuntu loader and shared libraries together.
RUN set -eu; \
    ldd /usr/local/bin/llama-server > /tmp/dependencies; \
    ! grep -q 'not found' /tmp/dependencies; \
    cd /; mkdir /rootfs; \
    awk '/=> \// { print $3 } /^[[:space:]]*\// { print $1 }' /tmp/dependencies | \
      xargs -r cp -L --parents -t /rootfs; \
    cp -L --parents -t /rootfs usr/local/bin/llama-server etc/ssl/certs/ca-certificates.crt usr/share/doc/*/copyright; \
    cp -a --parents -t /rootfs usr/share/common-licenses; \
    mkdir -m 1777 /rootfs/tmp; \
    chroot /rootfs /usr/local/bin/llama-server --version

FROM scratch AS runtime
COPY --from=build /rootfs/ /
COPY LICENSE-* SOURCES /usr/share/doc/aiah-llama/
ENTRYPOINT ["/usr/local/bin/llama-server"]

FROM runtime AS gemma-preload
COPY model-ranges/ /usr/share/aiah/model-ranges/
