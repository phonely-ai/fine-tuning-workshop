#!/usr/bin/env bash
# bootstrap/image/publish-payload.sh: publish the "payload" of the workshop image to the public S3 bucket: what
# the image (bootstrap/image/build.sh, tag <PAYLOAD_TAG>) holds on top of its base image, as gzip tar parts a pod
# unpacks over / with no credentials and no zstd (the base image has bash, curl, GNU tar 1.35, sha256sum, python3).
#
# Usage: bootstrap/image/publish-payload.sh [--dry-run] [--image-tar FILE | --image REF] [--work-dir DIR]
#                                           [--part-mib N] [--verify]
#   --dry-run     do everything except the upload: build the parts, check them in a container, print the objects
#                 that would be uploaded and the lock lines
#   --image-tar   an OCI layout or "docker save" tar of the image (skips the ECR login, pull and save)
#   --image       the image to pull and save (default <account>.dkr.ecr.<IMAGE_REGION>.amazonaws.com/<IMAGE_REPO>:<PAYLOAD_TAG>,
#                 named the way build.sh names it)
#   --work-dir    keep the parts, listings and reports in DIR (default: a temporary directory, removed on exit)
#   --part-mib    uncompressed size at which a new part starts, in MiB (default 1536; a part holds whole entries)
#   --allow-whiteouts  publish although the layers delete paths outside bake/ (a tar over / cannot delete; the
#                 paths stay as the base image has them and are listed in <work-dir>/parts/whiteouts-outside-bake.txt).
#                 Without it such a whiteout stops the run: "blocked: whiteout <path>"
#   --verify      publish nothing: download every object anonymously (no credentials), check them with
#                 "sha256sum -c manifest.txt", unpack them in order over a fresh container of the base image with
#                 "tar -xzf <part> -C / --numeric-owner", and compare that filesystem, entry by entry, with a
#                 container of the image (needs --image-tar or --image; the image is loaded and removed again)
#
# Steps of a publish run:
#   1. The image's layers above the base are the ones after the base's N: the image's first N rootfs.diff_ids must
#      equal the base's N (blob digests differ, build.sh recompresses every layer). Every whiteout found must be
#      under bake/ (the Dockerfile's last step removes /bake): any other one stops the run with
#      "blocked: whiteout <path>" before anything is uploaded.
#   2. Each such layer is rewritten, in order, into parts payload/<tag>/NN-layerLL-KK.tar.gz: member paths relative to
#      /, numeric owners, modes, mtimes, symlinks and hard links as in the layer, nothing under bake/, no whiteouts
#      (the output is deterministic: same layers, same bytes). An entry outside bake/ with extended attributes or
#      file capabilities (pax headers) stops the run with "blocked: xattrs" and the list.
#   3. The parts are unpacked in a fresh linux/amd64 container of the base image, which measures
#      PAYLOAD_EXTRACTED_BYTES (disk space of the unpacked entries, 512-byte blocks, hard links once).
#   4. The parts are uploaded, then manifest.txt (sha256sum output, one line per part, in extraction order) last, so
#      a reader never sees a half-published payload; one anonymous HEAD of manifest.txt follows. Re-running with the same layers overwrites the same keys.
#   5. The last lines are the KEY=value lines of bootstrap/image/payload.lock (the script does not write that file;
#      PAYLOAD_INPUTS_SHA256 is printed only when bootstrap/image/payload-inputs.sh exists and is executable).
#
# Settings, all from the environment:
#   PAYLOAD_BUCKET   bucket (default fine-tuning-workshop-921432330840-usw2)
#   PAYLOAD_REGION   its Region (default us-west-2)
#   PAYLOAD_TAG      image tag and key prefix payload/<tag>/ (default 84630b031450-nomodel)
#   BASE_IMAGE       the image's base (default the digest-pinned buildpack-deps:noble of bootstrap/image/Dockerfile)
#   IMAGE_REGION, IMAGE_REPO   ECR Region and repository of the default --image (us-west-2, fine-tuning-workshop)
#   AWS_PROFILE      credentials for the ECR pull and the upload (default prod, unless AWS_ACCESS_KEY_ID is set
#                    in the environment, e.g. short-lived credentials on a build host); --verify uses none
# Needs docker (Docker Desktop on a Mac), python3, zstd (the image's layers are zstd) and the aws CLI. Free disk:
# the parts (about 6 GB) in the work directory, plus 13 GB or more in Docker for every container --verify runs.
# Never unpacks onto the host: owners and case-sensitivity would be lost; every unpack is inside a container.
set -euo pipefail

say() { printf '%s [payload] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PAYLOAD_BUCKET=${PAYLOAD_BUCKET:-fine-tuning-workshop-921432330840-usw2}
PAYLOAD_REGION=${PAYLOAD_REGION:-us-west-2}
PAYLOAD_TAG=${PAYLOAD_TAG:-84630b031450-nomodel}
BASE_DIGEST=sha256:a4263e5271f82031e7f6697f9ffa0321e70686399465539defaf8b4a3bb3cbb0
BASE_IMAGE=${BASE_IMAGE:-public.ecr.aws/docker/library/buildpack-deps:noble@$BASE_DIGEST}
IMAGE_REGION=${IMAGE_REGION:-us-west-2}
IMAGE_REPO=${IMAGE_REPO:-fine-tuning-workshop}
if [ -z "${AWS_ACCESS_KEY_ID:-}" ]; then export AWS_PROFILE=${AWS_PROFILE:-prod}; fi
PREFIX=payload/$PAYLOAD_TAG

dry_run=0 verify=0 allow_whiteouts=0 image_tar='' image_ref='' work='' part_mib=1536
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) dry_run=1 ;;
    --verify) verify=1 ;;
    --allow-whiteouts) allow_whiteouts=1 ;;
    --image-tar) image_tar=${2:?--image-tar needs a file}; shift ;;
    --image) image_ref=${2:?--image needs a reference}; shift ;;
    --work-dir) work=${2:?--work-dir needs a directory}; shift ;;
    --part-mib) part_mib=${2:?--part-mib needs a number}; shift ;;
    -h | --help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done
[ -z "$image_tar" ] || [ -z "$image_ref" ] || die "give --image-tar or --image, not both"
[ -z "$image_tar" ] || [ -f "$image_tar" ] || die "no such file: $image_tar"
case $part_mib in '' | *[!0-9]* | 0) die "--part-mib must be a positive number" ;; esac
[ "$verify" = 0 ] || [ "$dry_run" = 0 ] || die "--verify publishes nothing; drop --dry-run"
for tool in docker python3 aws; do command -v "$tool" >/dev/null 2>&1 || die "$tool not found"; done
command -v zstd >/dev/null 2>&1 || die "zstd not found (the image's layers are zstd)"
docker info >/dev/null 2>&1 || die "docker is not running"

if [ -z "$work" ]; then
  work=$(mktemp -d "${TMPDIR:-/tmp}/publish-payload.XXXXXX")
  cleanup_work=1
else
  mkdir -p "$work"
  work=$(cd "$work" && pwd)
  cleanup_work=0
fi
containers=() loaded_image=''
cleanup() {
  if [ ${#containers[@]} -gt 0 ]; then docker rm -f "${containers[@]}" >/dev/null 2>&1 || true; fi
  if [ -n "$loaded_image" ]; then docker image rm "$loaded_image" >/dev/null 2>&1 || true; fi
  if [ "$cleanup_work" = 1 ]; then rm -rf "$work"; fi
}
trap cleanup EXIT

# Runs inside the containers, as /run/pub/list.py (/run is outside every listed path).
#   list OUT      one line per path outside /proc /sys /dev /tmp /run and the files Docker injects:
#                 path, type, mode, uid, gid, size, sha256 of regular files or the target of symlinks
#   measure FILE  allocated and apparent bytes of the paths named in FILE (as they are now, hard links once)
cat >"$work/list.py" <<'PY'
import hashlib, os, stat, sys

EXCLUDED_DIRS = ("/proc", "/sys", "/dev", "/tmp", "/run")
EXCLUDED_FILES = ("/etc/hosts", "/etc/hostname", "/etc/resolv.conf", "/.dockerenv")
KINDS = {stat.S_IFREG: "f", stat.S_IFDIR: "d", stat.S_IFLNK: "l", stat.S_IFCHR: "c", stat.S_IFBLK: "b",
         stat.S_IFIFO: "p", stat.S_IFSOCK: "s"}


def line(path, st):
    kind = KINDS[stat.S_IFMT(st.st_mode)]
    extra, size = "-", "-"
    if kind == "f":
        size = st.st_size
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        extra = h.hexdigest()
    elif kind == "l":
        extra = os.readlink(path)
        size = st.st_size
    return "\t".join(map(str, (path, kind, "%04o" % stat.S_IMODE(st.st_mode), st.st_uid, st.st_gid, size, extra)))


def walk(path, out):
    out.append(line(path, os.lstat(path)))
    if not stat.S_ISDIR(os.lstat(path).st_mode):
        return
    for name in sorted(os.listdir(path)):
        child = path.rstrip("/") + "/" + name
        if child in EXCLUDED_DIRS or child in EXCLUDED_FILES:
            continue
        walk(child, out)


if sys.argv[1] == "list":
    lines = []
    walk("/", lines)
    with open(sys.argv[2], "w", encoding="utf-8", errors="surrogateescape", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
else:
    seen, allocated, apparent, entries = set(), 0, 0, 0
    with open(sys.argv[2], encoding="utf-8", errors="surrogateescape") as f:
        for name in f:
            st = os.lstat("/" + name.rstrip("\n").rstrip("/"))
            entries += 1
            if (st.st_dev, st.st_ino) in seen:
                continue
            seen.add((st.st_dev, st.st_ino))
            allocated += st.st_blocks * 512
            if stat.S_ISREG(st.st_mode):
                apparent += st.st_size
    print("entries=%d unique_inodes=%d allocated_bytes=%d apparent_bytes=%d" % (entries, len(seen), allocated, apparent))
PY

# Rewrites the image's layers above the base into parts. Exit 3: whiteout outside bake/; 4: xattrs.
cat >"$work/split.py" <<'PY'
import concurrent.futures, gzip, hashlib, io, json, os, shutil, subprocess, sys, tarfile, threading

image_tar, base_ids_file, outdir, part_bytes = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
allow_whiteouts = sys.argv[5] == "1"
XATTR_PREFIXES = ("SCHILY.xattr.", "LIBARCHIVE.xattr.", "security.", "system.")


def fail(code, message):
    print(message)
    sys.exit(code)


class Slice(io.RawIOBase):
    def __init__(self, path, offset, size):
        self.f, self.left = open(path, "rb"), size
        self.f.seek(offset)

    def readable(self):
        return True

    def readinto(self, buf):
        n = min(len(buf), self.left)
        if n <= 0:
            return 0
        got = self.f.readinto(memoryview(buf)[:n])
        self.left -= got
        return got

    def close(self):
        self.f.close()
        super().close()


tf = tarfile.open(image_tar, "r:")
members = {m.name: m for m in tf.getmembers()}


def read_json(name):
    return json.load(tf.extractfile(members[name]))


def blob_name(digest):
    return "blobs/" + digest.replace(":", "/")


def amd64_manifests(doc):
    """The linux/amd64 image manifests under an OCI index or manifest (digest -> manifest)."""
    found = {}
    for desc in doc.get("manifests", []):
        sub = read_json(blob_name(desc["digest"]))
        platform = desc.get("platform", {})
        if "manifests" in sub:
            found.update(amd64_manifests(sub))
        elif platform.get("os") == "linux" and platform.get("architecture") == "amd64" and "layers" in sub:
            found[desc["digest"]] = sub
    return found


if "index.json" in members:  # OCI layout (docker save with the containerd image store)
    candidates = amd64_manifests(read_json("index.json"))
    if len(candidates) != 1:
        fail(2, "ERROR: expected one linux/amd64 image in the tar, found %d" % len(candidates))
    manifest = next(iter(candidates.values()))
    config = read_json(blob_name(manifest["config"]["digest"]))
    layer_members = [members[blob_name(layer["digest"])] for layer in manifest["layers"]]
elif "manifest.json" in members:  # docker-archive (classic image store)
    entries = read_json("manifest.json")
    if len(entries) != 1:
        fail(2, "ERROR: expected one image in the tar, found %d" % len(entries))
    config = read_json(entries[0]["Config"])
    layer_members = [members[name] for name in entries[0]["Layers"]]
else:
    fail(2, "ERROR: the tar is neither an OCI layout nor a docker save archive")

image_ids = config["rootfs"]["diff_ids"]
base_ids = json.load(open(base_ids_file))
if len(image_ids) != len(layer_members):
    fail(2, "ERROR: %d diff_ids but %d layers" % (len(image_ids), len(layer_members)))
if len(image_ids) <= len(base_ids) or image_ids[:len(base_ids)] != base_ids:
    fail(2, "ERROR: the image's first %d diff_ids are not the base's" % len(base_ids))
print("base diff_ids (%d):" % len(base_ids))
for d in base_ids:
    print("  " + d)
print("image diff_ids (%d), the first %d equal the base's:" % (len(image_ids), len(base_ids)))
for i, d in enumerate(image_ids):
    print("  %02d %s%s" % (i, d, "  (base)" if i < len(base_ids) else ""))


def open_layer(member):
    """A tar stream of the layer's uncompressed content, and a function that finishes and checks it."""
    raw = io.BufferedReader(Slice(image_tar, member.offset_data, member.size), 1 << 20)
    magic = raw.peek(4)[:4]
    if magic == b"\x28\xb5\x2f\xfd":
        proc = subprocess.Popen(["zstd", "-dc", "-q"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

        def feed():
            try:
                shutil.copyfileobj(raw, proc.stdin, 1 << 20)
            except BrokenPipeError:
                pass
            finally:
                proc.stdin.close()

        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()

        def finish():
            while proc.stdout.read(1 << 20):
                pass
            feeder.join()
            if proc.wait() != 0:
                fail(2, "ERROR: zstd failed on a layer")

        return io.BufferedReader(proc.stdout, 1 << 20), finish
    if magic[:2] == b"\x1f\x8b":
        return gzip.GzipFile(fileobj=raw), lambda: None
    return raw, lambda: None


def normalize(name):
    while name.startswith("./") or name.startswith("/"):
        name = name[2:] if name.startswith("./") else name[1:]
    return name.rstrip("/")


def under_bake(name):
    return name == "bake" or name.startswith("bake/")


class Parts:
    """Writes tar parts, starting a new one when the current holds part_bytes; each finished part is
    compressed by its own deterministic "gzip -n" process while the next one is being written."""

    def __init__(self):
        self.written, self.raw_bytes, self.tar, self.running = [], 0, None, []

    def add(self, layer, info, data):
        if self.tar is None:
            index = sum(1 for p in self.written if p[0] == layer) + 1
            self.tmp = os.path.join(outdir, "tmp-%02d-%02d.tar" % (layer, index))
            self.tar = tarfile.open(self.tmp, mode="w", format=tarfile.PAX_FORMAT)
            self.raw_bytes, self.layer, self.index = 0, layer, index
        self.tar.addfile(info, data)
        self.raw_bytes += 512 + (info.size if info.isreg() else 0)
        if self.raw_bytes >= part_bytes:
            self.close()

    def close(self):
        if self.tar is None:
            return
        self.tar.close()
        self.tar = None
        while len(self.running) >= (os.cpu_count() or 4):
            self.reap(self.running[0])
        out = self.tmp + ".gz"
        proc = subprocess.Popen(["gzip", "-n", "-6", "-c", self.tmp], stdout=open(out, "wb"))
        self.running.append((proc, self.tmp, out))
        self.written.append((self.layer, self.index, out))

    def reap(self, item):
        proc, raw, out = item
        if proc.wait() != 0:
            fail(2, "ERROR: gzip failed on " + raw)
        os.remove(raw)
        self.running.remove(item)

    def finish(self):
        self.close()
        for item in list(self.running):
            self.reap(item)


parts = Parts()
whiteouts, xattrs, pax_keys, names = [], [], {}, []
summary = []
for layer in range(len(base_ids), len(image_ids)):
    stream, finish = open_layer(layer_members[layer])
    kept = dropped = 0
    tin = tarfile.open(fileobj=stream, mode="r|")
    for m in tin:
        name = normalize(m.name)
        for key in m.pax_headers:
            pax_keys[key] = pax_keys.get(key, 0) + 1
        base = name.rsplit("/", 1)[-1]
        if base.startswith(".wh."):
            target = normalize(name[:-len(base)] + base[4:]) if base != ".wh..wh..opq" else normalize(name[:-len(base)])
            whiteouts.append((layer, name, "opaque" if base == ".wh..wh..opq" else "delete"))
            if not under_bake(target) and not allow_whiteouts:
                fail(3, "blocked: whiteout " + name)
            dropped += 1
            continue
        if name == "":
            dropped += 1
            continue
        if under_bake(name):
            dropped += 1
            continue
        if m.islnk() and under_bake(normalize(m.linkname)):
            fail(2, "ERROR: %s is a hard link to %s, which is not published" % (name, m.linkname))
        if m.issparse():
            fail(2, "ERROR: sparse entry %s" % name)
        marked = [k for k in m.pax_headers if k.startswith(XATTR_PREFIXES)]
        if marked:
            xattrs.append((name, marked))
            continue
        m.name = name
        if m.islnk():
            m.linkname = normalize(m.linkname)
        m.pax_headers = {}
        parts.add(layer, m, tin.extractfile(m) if m.isreg() else None)
        names.append(name + ("/" if m.isdir() else ""))
        kept += 1
    finish()
    parts.close()
    summary.append((layer, kept, dropped))
    print("layer %02d: %d entries kept, %d dropped (under bake/ or whiteouts)" % (layer, kept, dropped), flush=True)

print("whiteouts found (%d):" % len(whiteouts))
outside = []
for layer, name, kind in whiteouts:
    base = name.rsplit("/", 1)[-1]
    target = normalize(name[:-len(base)] + base[4:]) if kind == "delete" else normalize(name[:-len(base)])
    if not under_bake(target):
        outside.append("layer %02d %s %s" % (layer, kind, name))
    print("  layer %02d %s %s%s" % (layer, kind, name, "" if under_bake(target) else "  (outside bake/, left in place)"))
with open(os.path.join(outdir, "whiteouts-outside-bake.txt"), "w") as f:
    f.write("".join(line + "\n" for line in outside))
if xattrs:
    print("blocked: xattrs")
    for name, keys in xattrs:
        print("  %s %s" % (name, ",".join(keys)))
    sys.exit(4)
print("pax header keys on kept and dropped entries: " + (", ".join("%s=%d" % kv for kv in sorted(pax_keys.items())) or "none"))

parts.finish()
final = []
for number, (layer, index, tmp) in enumerate(parts.written, 1):
    name = "%02d-layer%02d-%02d.tar.gz" % (number, layer, index)
    os.rename(tmp, os.path.join(outdir, name))
    final.append(name)


def sha256_of(name):
    h = hashlib.sha256()
    with open(os.path.join(outdir, name), "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


with concurrent.futures.ThreadPoolExecutor(os.cpu_count() or 4) as pool:
    lines = ["%s  %s\n" % (digest, name) for digest, name in zip(pool.map(sha256_of, final), final)]
if not final:
    fail(2, "ERROR: the image holds nothing above the base outside bake/")
with open(os.path.join(outdir, "manifest.txt"), "w") as f:
    f.writelines(lines)
with open(os.path.join(outdir, "names.txt"), "w", encoding="utf-8", errors="surrogateescape") as f:
    f.write("\n".join(names) + "\n")
print("parts (%d):" % len(final))
for line in lines:
    digest, name = line.split()
    print("  %10d  %s  %s" % (os.path.getsize(os.path.join(outdir, name)), digest, name))
PY

in_container() { # in_container <name> <image> <mount-dir> <command...>: runs with /run/pub/{list.py,out,payload}
  local name=$1 image=$2 mount=$3
  shift 3
  containers+=("$name")
  docker run --name "$name" --platform linux/amd64 --entrypoint /bin/bash \
    -v "$work/list.py:/run/pub/list.py:ro" -v "$work/out:/run/pub/out" ${mount:+-v "$mount:/run/pub/payload:ro"} \
    "$image" -c "$@"
  docker rm "$name" >/dev/null
}

# unpack_check <parts dir> <want listing 0|1>: manifest check, unpack in order in a fresh base container, measure.
unpack_check() {
  mkdir -p "$work/out"
  rm -f "$work/out/measure.txt" "$work/out/payload.list"
  # shellcheck disable=SC2016
  in_container "payload-unpack-$$" "$BASE_IMAGE" "$1" '
set -euo pipefail
cd /run/pub/payload
sha256sum -c manifest.txt
names=/run/pub/payload/names.txt
if [ ! -f "$names" ]; then
  names=/run/pub/out/names.txt
  while read -r _ part; do tar -tzf "/run/pub/payload/$part"; done <manifest.txt >"$names"
fi
while read -r _ part; do
  tar -xzf "/run/pub/payload/$part" -C / --numeric-owner
done <manifest.txt
/usr/bin/python3 -B /run/pub/list.py measure "$names" >/run/pub/out/measure.txt
if [ "$1" = 1 ]; then /usr/bin/python3 -B /run/pub/list.py list /run/pub/out/payload.list; fi
' _ "$2"
  EXTRACTED_BYTES=$(sed -n 's/.*allocated_bytes=\([0-9]*\).*/\1/p' "$work/out/measure.txt")
  [ -n "$EXTRACTED_BYTES" ] || die "no measurement from the unpacked container"
  say "unpacked in a fresh base container: $(cat "$work/out/measure.txt")"
}

# Anonymous: no credentials, no profile, no config file.
anon() { env -i PATH="$PATH" HOME=/nonexistent AWS_CONFIG_FILE=/dev/null AWS_SHARED_CREDENTIALS_FILE=/dev/null aws "$@" --no-sign-request --region "$PAYLOAD_REGION"; }

lock_line() { printf '%s=%s\n' "$1" "$2"; }

if [ "$verify" = 1 ]; then
  [ -n "$image_tar" ] || [ -n "$image_ref" ] || die "--verify needs --image-tar or --image"
  say "Downloading s3://$PAYLOAD_BUCKET/$PREFIX/ anonymously"
  mkdir -p "$work/download" "$work/out"
  anon s3 ls "s3://$PAYLOAD_BUCKET/$PREFIX/" | tee "$work/download/objects.txt"
  anon s3 cp --only-show-errors "s3://$PAYLOAD_BUCKET/$PREFIX/manifest.txt" "$work/download/manifest.txt"
  while read -r _ part; do
    anon s3 cp --only-show-errors "s3://$PAYLOAD_BUCKET/$PREFIX/$part" "$work/download/$part"
  done <"$work/download/manifest.txt"
  say "sha256sum -c manifest.txt on the downloaded bytes"
  (cd "$work/download" && sha256sum -c manifest.txt)
  unpack_check "$work/download" 1
  if [ -n "$image_tar" ]; then
    say "Loading $image_tar"
    load_out=$(docker load -i "$image_tar")
    printf '%s\n' "$load_out"
    image_ref=$(printf '%s\n' "$load_out" | sed -n 's/^Loaded image: //p' | tail -n1)
    [ -n "$image_ref" ] || die "docker load printed no image reference"
    loaded_image=$image_ref
  fi
  say "Listing the image's filesystem"
  in_container "payload-image-$$" "$image_ref" '' '/usr/bin/python3 -B /run/pub/list.py list /run/pub/out/image.list'
  diff "$work/out/image.list" "$work/out/payload.list" >"$work/out/list.diff" || true
  say "image listing   : $(wc -l <"$work/out/image.list" | tr -d ' ') entries, sha256 $(sha256sum "$work/out/image.list" | cut -d' ' -f1)"
  say "payload listing : $(wc -l <"$work/out/payload.list" | tr -d ' ') entries, sha256 $(sha256sum "$work/out/payload.list" | cut -d' ' -f1)"
  say "diff: $(wc -l <"$work/out/list.diff" | tr -d ' ') lines"
  [ ! -s "$work/out/list.diff" ] || { head -n 40 "$work/out/list.diff"; die "the unpacked payload differs from the image"; }
  say "equal; PAYLOAD_EXTRACTED_BYTES=$EXTRACTED_BYTES"
  [ "$cleanup_work" = 1 ] || say "listings are in $work/out"
  exit 0
fi

# 1. The image tar and the base's diff_ids.
if [ -z "$image_tar" ]; then
  if [ -z "$image_ref" ]; then
    account=$(aws sts get-caller-identity --query Account --output text)
    image_ref=$account.dkr.ecr.$IMAGE_REGION.amazonaws.com/$IMAGE_REPO:$PAYLOAD_TAG
  fi
  registry=${image_ref%%/*}
  case $registry in *.dkr.ecr.*.amazonaws.com)
    aws ecr get-login-password --region "$IMAGE_REGION" | docker login --username AWS --password-stdin "$registry" ;;
  esac
  say "Pulling and saving $image_ref"
  docker pull --platform linux/amd64 "$image_ref"
  docker save --platform linux/amd64 -o "$work/image.tar" "$image_ref" 2>/dev/null || docker save -o "$work/image.tar" "$image_ref"
  image_tar=$work/image.tar
fi
docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 || docker pull --platform linux/amd64 "$BASE_IMAGE"
# --platform needs a recent docker; without it the image is the one pulled for linux/amd64
{ docker image inspect --platform linux/amd64 --format '{{json .RootFS.Layers}}' "$BASE_IMAGE" 2>/dev/null ||
  docker image inspect --format '{{json .RootFS.Layers}}' "$BASE_IMAGE"; } >"$work/base-diff-ids.json"
grep -q sha256 "$work/base-diff-ids.json" || die "no layers for $BASE_IMAGE"

# 2. The parts. Nothing has been uploaded if this stops.
mkdir -p "$work/parts" "$work/out"
rm -f "$work/parts"/*
say "Rewriting the layers above the base into parts under $work/parts"
python3 - "$image_tar" "$work/base-diff-ids.json" "$work/parts" $((part_mib * 1024 * 1024)) "$allow_whiteouts" <"$work/split.py" ||
  { code=$?; die "no payload produced (exit $code)"; }

# 3. Unpack check and measurement.
unpack_check "$work/parts" 0

# 4. Upload.
parts=()
while read -r _ part; do parts+=("$part"); done <"$work/parts/manifest.txt"
total=0
for part in "${parts[@]}"; do total=$((total + $(wc -c <"$work/parts/$part"))); done
manifest_sha=$(sha256sum "$work/parts/manifest.txt" | cut -d' ' -f1)
if [ "$dry_run" = 1 ]; then
  say "dry run: would upload to s3://$PAYLOAD_BUCKET/$PREFIX/ (nothing uploaded):"
  for part in "${parts[@]}"; do printf '  %12d  %s\n' "$(wc -c <"$work/parts/$part")" "$part"; done
  printf '  %12d  manifest.txt (last)\n' "$(wc -c <"$work/parts/manifest.txt")"
else
  say "Uploading ${#parts[@]} parts, then manifest.txt, to s3://$PAYLOAD_BUCKET/$PREFIX/ (credentials: ${AWS_PROFILE:-environment})"
  pids=()
  for part in "${parts[@]}"; do
    aws s3 cp --only-show-errors --region "$PAYLOAD_REGION" --content-type application/gzip \
      "$work/parts/$part" "s3://$PAYLOAD_BUCKET/$PREFIX/$part" &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || die "upload failed"; done
  aws s3 cp --only-show-errors --region "$PAYLOAD_REGION" --content-type text/plain \
    "$work/parts/manifest.txt" "s3://$PAYLOAD_BUCKET/$PREFIX/manifest.txt"
  # One anonymous HEAD: the public read works and the manifest is the size that was uploaded.
  served=$(anon s3api head-object --bucket "$PAYLOAD_BUCKET" --key "$PREFIX/manifest.txt" --query ContentLength --output text)
  [ "$served" = "$(wc -c <"$work/parts/manifest.txt" | tr -d ' ')" ] || die "anonymous HEAD of manifest.txt: $served bytes"
  say "anonymous HEAD of manifest.txt: $served bytes"
fi

# 5. The lock lines.
inputs=''
if [ -x "$ROOT/bootstrap/image/payload-inputs.sh" ]; then inputs=$("$ROOT/bootstrap/image/payload-inputs.sh"); fi
say "Lock lines for bootstrap/image/payload.lock:"
lock_line PAYLOAD_BUCKET "$PAYLOAD_BUCKET"
lock_line PAYLOAD_REGION "$PAYLOAD_REGION"
lock_line PAYLOAD_TAG "$PAYLOAD_TAG"
lock_line PAYLOAD_BASE_DIGEST "$BASE_DIGEST"
lock_line PAYLOAD_MANIFEST_SHA256 "$manifest_sha"
lock_line PAYLOAD_COMPRESSED_BYTES "$total"
lock_line PAYLOAD_EXTRACTED_BYTES "$EXTRACTED_BYTES"
if [ -n "$inputs" ]; then lock_line PAYLOAD_INPUTS_SHA256 "$inputs"; fi
