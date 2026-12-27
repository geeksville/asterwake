# Sourced by linux/build.sh, linux/build-sdl3.sh and linux/appimage/build-appimage.sh, with ROOT set to the repository.
# NX_IMG: the cross image (NX_CROSS_IMAGE, else nx-linux-cross:24.04), built from linux/Dockerfile when it is missing.
# nx_run '<command>': runs it in that image with the repository at /src. NX_CONTAINER / DOCKER picks the runtime, else
# docker when installed and podman otherwise (as on Armada OS). Rootless Docker/Podman maps the caller to the container's
# root, so there the container runs as root (its files are the caller's; -u <uid>:<gid> could not write to /src);
# otherwise it runs as the caller.
NX_CONTAINER=${NX_CONTAINER:-${DOCKER:-}}
if [ -z "$NX_CONTAINER" ]; then
  if command -v docker >/dev/null 2>&1; then NX_CONTAINER=docker
  elif command -v podman >/dev/null 2>&1; then NX_CONTAINER=podman
  else echo "[RED] docker or podman is needed for the Linux build container" >&2; exit 1; fi
fi
NX_IMG=${NX_CROSS_IMAGE:-nx-linux-cross:24.04}
"$NX_CONTAINER" image inspect "$NX_IMG" >/dev/null 2>&1 || "$NX_CONTAINER" build -q -t "$NX_IMG" "$ROOT/linux" >/dev/null
if "$NX_CONTAINER" info -f '{{.Host.Security.Rootless}}' 2>/dev/null | grep -q true || "$NX_CONTAINER" info -f '{{.SecurityOptions}}' 2>/dev/null | grep -q rootless; then NX_USER=0:0; else NX_USER=$(id -u):$(id -g); fi
# SELinux hosts (Fedora / Armada OS) need the private label on a bind mount for the container to read and write it
case "$NX_CONTAINER" in
  podman) if command -v getenforce >/dev/null 2>&1 && [ "$(getenforce 2>/dev/null || true)" = Enforcing ]; then NX_VOL="$ROOT:/src:Z"; else NX_VOL="$ROOT:/src"; fi ;;
  *) NX_VOL="$ROOT:/src" ;;
esac
nx_run() { "$NX_CONTAINER" run --rm -u "$NX_USER" -v "$NX_VOL" -w /src "$NX_IMG" sh -c "$1"; }
