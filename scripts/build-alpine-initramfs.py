#!/usr/bin/env python3
"""Build a self-contained, interactive Alpine Linux ARM64 (aarch64) live initramfs
for Silica with fastfetch, htop, bash, nano, lspci, curl, and automatic VirtIO
keyboard/mouse/net/simpledrm bringup.
"""

import gzip
import io
import os
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.request

ALPINE_VER = "v3.21"
ARCH = "aarch64"
MIRROR = f"https://dl-cdn.alpinelinux.org/alpine/{ALPINE_VER}"

WANTED_PKGS = [
    "fastfetch",
    "htop",
    "bash",
    "nano",
    "pciutils",
    "pciutils-libs",
    "hwdata-pci",
    "ncurses-libs",
    "libncursesw",
    "ncurses-terminfo-base",
    "readline",
    "yyjson",
    "libgcc",
    "libstdc++",
    "zlib",
    "file",
    "libmagic",
    "kmod",
    "libkmod",
    "zstd-libs",
    "xz-libs",
]

BASE_INITRAMFS = "target/esp/EFI/Silica/linux/initramfs.base"
OUT_INITRAMFS = "target/esp/EFI/Silica/linux/initramfs"


CACHE_DIR = "/tmp/silica-apk-cache"


def fetch(url: str) -> bytes:
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = url.rsplit("/", 1)[-1]
    if "APKINDEX" in key:
        key = url.split("/alpine/")[1].replace("/", "_")
    cpath = os.path.join(CACHE_DIR, key)
    if os.path.exists(cpath):
        with open(cpath, "rb") as f:
            return f.read()
    req = urllib.request.Request(url, headers={"User-Agent": "Silica-Builder/0.2"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    with open(cpath, "wb") as f:
        f.write(data)
    return data


def parse_apkindex(repo: str) -> dict[str, tuple[str, str]]:
    """Return {pkg_name: (version, repo)} from APKINDEX.tar.gz."""
    url = f"{MIRROR}/{repo}/{ARCH}/APKINDEX.tar.gz"
    raw = fetch(url)
    pkgs: dict[str, tuple[str, str]] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        idx_data = tf.extractfile("APKINDEX").read().decode("utf-8", "replace")
    cur_p = None
    cur_v = None
    for line in idx_data.splitlines():
        if line == "":
            if cur_p and cur_v:
                pkgs[cur_p] = (cur_v, repo)
            cur_p = None
            cur_v = None
        elif line.startswith("P:"):
            cur_p = line[2:].strip()
        elif line.startswith("V:"):
            cur_v = line[2:].strip()
    if cur_p and cur_v:
        pkgs[cur_p] = (cur_v, repo)
    return pkgs


def extract_cpio_newc(cpio_bytes: bytes, dest: str) -> None:
    pos = 0
    n = len(cpio_bytes)
    while pos + 110 <= n:
        if cpio_bytes[pos : pos + 6] != b"070701":
            break
        mode = int(cpio_bytes[pos + 14 : pos + 22], 16)
        filesize = int(cpio_bytes[pos + 54 : pos + 62], 16)
        namesize = int(cpio_bytes[pos + 94 : pos + 102], 16)
        name_start = pos + 110
        name = cpio_bytes[name_start : name_start + namesize - 1].decode("utf-8", "replace")
        data_start = (name_start + namesize + 3) & ~3
        data = cpio_bytes[data_start : data_start + filesize]
        pos = (data_start + filesize + 3) & ~3
        if name == "TRAILER!!!":
            break
        rel = name.lstrip("/")
        if not rel or rel == ".":
            continue
        out_path = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        ft = stat.S_IFMT(mode)
        if ft == stat.S_IFDIR:
            os.makedirs(out_path, exist_ok=True)
        elif ft == stat.S_IFLNK:
            if os.path.lexists(out_path):
                os.unlink(out_path)
            os.symlink(data.decode("utf-8", "replace"), out_path)
        elif ft == stat.S_IFREG:
            if os.path.lexists(out_path):
                os.unlink(out_path)
            with open(out_path, "wb") as f:
                f.write(data)
            os.chmod(out_path, stat.S_IMODE(mode) or 0o644)


def extract_apk(apk_bytes: bytes, dest: str) -> None:
    # Alpine .apk files are concatenated gzip streams; the last stream is the data tar.gz
    # Find all gzip headers (1f 8b 08) and extract the data stream
    with tarfile.open(fileobj=io.BytesIO(apk_bytes), mode="r:gz") as tf:
        # Check if first stream is signature/control; if so, skip to last stream
        names = tf.getnames()
    if any(n.startswith(".SIGN.") or n == ".PKGINFO" for n in names):
        # Find second/last gzip member
        offsets = []
        idx = 0
        while True:
            idx = apk_bytes.find(b"\x1f\x8b\x08", idx)
            if idx == -1:
                break
            offsets.append(idx)
            idx += 3
        for off in reversed(offsets):
            try:
                with tarfile.open(fileobj=io.BytesIO(apk_bytes[off:]), mode="r:gz") as tf:
                    members = [
                        m for m in tf.getmembers()
                        if not m.name.startswith(".") and not m.name.startswith("usr/share/man") and not m.name.startswith("usr/share/doc")
                    ]
                    if members:
                        for m in members:
                            out_path = os.path.join(dest, m.name.lstrip("/"))
                            os.makedirs(os.path.dirname(out_path), exist_ok=True)
                            if m.isdir():
                                os.makedirs(out_path, exist_ok=True)
                            elif m.issym():
                                if os.path.lexists(out_path):
                                    os.unlink(out_path)
                                os.symlink(m.linkname, out_path)
                            elif m.isreg():
                                fobj = tf.extractfile(m)
                                if fobj:
                                    if os.path.lexists(out_path):
                                        os.unlink(out_path)
                                    with open(out_path, "wb") as out_f:
                                        out_f.write(fobj.read())
                                    os.chmod(out_path, m.mode & 0o7777)
                        return
            except Exception:
                continue


def pack_cpio_newc(root: str) -> bytes:
    out = io.BytesIO()
    ino = 1
    entries = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        rel_dir = os.path.relpath(dirpath, root)
        if rel_dir != ".":
            entries.append((rel_dir, dirpath))
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root)
            entries.append((rel, p))
        for dn in list(dirnames):
            p = os.path.join(dirpath, dn)
            if os.path.islink(p):
                rel = os.path.relpath(p, root)
                entries.append((rel, p))
                dirnames.remove(dn)

    def write_entry(name: str, mode: int, data: bytes, nlink: int = 1) -> None:
        nonlocal ino
        nb = name.encode("utf-8") + b"\x00"
        hdr = (
            f"070701{ino:08x}{mode:08x}{0:08x}{0:08x}{nlink:08x}"
            f"{0:08x}{len(data):08x}{0:08x}{0:08x}{0:08x}{0:08x}"
            f"{len(nb):08x}{0:08x}"
        ).encode("ascii")
        ino += 1
        out.write(hdr)
        out.write(nb)
        pad = (4 - ((110 + len(nb)) % 4)) % 4
        if pad:
            out.write(b"\x00" * pad)
        if data:
            out.write(data)
            dpad = (4 - (len(data) % 4)) % 4
            if dpad:
                out.write(b"\x00" * dpad)

    for rel, full in entries:
        st = os.lstat(full)
        if stat.S_ISLNK(st.st_mode):
            target = os.readlink(full).encode("utf-8")
            write_entry(rel, stat.S_IFLNK | 0o777, target)
        elif stat.S_ISDIR(st.st_mode):
            write_entry(rel, stat.S_IFDIR | (stat.S_IMODE(st.st_mode) or 0o755), b"", nlink=2)
        elif stat.S_ISREG(st.st_mode):
            with open(full, "rb") as f:
                data = f.read()
            write_entry(rel, stat.S_IFREG | (stat.S_IMODE(st.st_mode) or 0o644), data)

    write_entry("TRAILER!!!", 0, b"")
    return out.getvalue()


INIT_SCRIPT = r"""#!/bin/sh
/bin/busybox --install -s 2>/dev/null
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export TERM=linux
export HOME=/root
export LANG=C.UTF-8

mount -t proc proc /proc 2>/dev/null
mount -t sysfs sysfs /sys 2>/dev/null
mount -t devtmpfs devtmpfs /dev 2>/dev/null
mkdir -p /dev/pts /dev/shm /tmp /run /root
mount -t devpts devpts /dev/pts 2>/dev/null
mount -t tmpfs tmpfs /tmp 2>/dev/null
mount -t tmpfs tmpfs /run 2>/dev/null

hostname silica-arm64

# Load VirtIO Keyboard/Mouse/Net/Blk drivers
for m in virtio_input virtio_net virtio_blk evdev; do
    modprobe "$m" 2>/dev/null
done
# Load simpledrm in background so init never blocks on DRM workqueues
modprobe simpledrm 2>/dev/null &
for _ in 1 2 3 4 5 6 7 8 9 10; do
    [ -c /dev/fb0 ] && break
    usleep 50000 2>/dev/null || break
done

# Bring up loopback & eth0 in background so boot never blocks
ip link set lo up 2>/dev/null || ifconfig lo 127.0.0.1 up 2>/dev/null
if [ -d /sys/class/net/eth0 ]; then
    (
        ip link set eth0 up 2>/dev/null || ifconfig eth0 up 2>/dev/null
        udhcpc -i eth0 -b -q 2>/dev/null
    ) &
fi

# Configure fastfetch custom CPU name from Silica UEFI Setup (via DTB /silica,cpu-name)
if [ -r /sys/firmware/devicetree/base/silica,cpu-name ]; then
    SILICA_CPU=$(tr -d '\000' < /sys/firmware/devicetree/base/silica,cpu-name | tr -d '"\\')
    if [ -n "$SILICA_CPU" ]; then
        mkdir -p /root/.config/fastfetch
        cat > /root/.config/fastfetch/config.jsonc <<EOF
{
  "logo": { "type": "auto" },
  "modules": [
    "title",
    "separator",
    "os",
    "host",
    "kernel",
    "uptime",
    "shell",
    "display",
    { "type": "cpu", "format": "$SILICA_CPU" },
    "memory",
    "swap",
    "disk",
    "locale",
    "break",
    "colors"
  ]
}
EOF
    fi
fi

# Print welcome banner + fastfetch directly to /dev/tty0 and /dev/console
show_banner() {
    echo ""
    echo "=================================================================="
    echo "  Welcome to Silica ARM64 Linux (Alpine 3.21 aarch64 on x86_64!)"
    echo "  Tools: fastfetch | htop | lspci | nano | bash | free | dmesg"
    echo "=================================================================="
    echo ""
    if command -v fastfetch >/dev/null 2>&1; then
        if [ -f /root/.config/fastfetch/config.jsonc ]; then
            fastfetch --config /root/.config/fastfetch/config.jsonc --logo alpine 2>/dev/null || fastfetch 2>/dev/null
        else
            fastfetch --logo alpine 2>/dev/null || fastfetch 2>/dev/null
        fi
    fi
    echo ""
    echo "PCI devices:"
    lspci 2>/dev/null || true
    echo ""
    echo "Input devices:"
    grep -H "" /sys/class/input/input*/name 2>/dev/null || true
    echo ""
    echo "Type 'poweroff -f' or 'reboot -f' to restart."
    echo ""
}

echo "<6>[init] banner start" >/dev/kmsg
show_banner >/dev/tty0 2>&1
echo "<6>[init] banner done, launching bash on tty1" >/dev/kmsg

SHELL_BIN=/bin/bash
[ -x "$SHELL_BIN" ] || SHELL_BIN=/bin/sh

chvt 1 2>/dev/null || true
while true; do
    if [ -c /dev/tty1 ]; then
        setsid /bin/sh -c 'exec /bin/silica-shell </dev/tty1 >/dev/tty1 2>&1'
        echo "<6>[init] shell exited rc=$?" >/dev/kmsg
    else
        /bin/sh -i
    fi
    sleep 1
done
"""


def main() -> None:
    if not os.path.exists(BASE_INITRAMFS):
        shutil.copy2(OUT_INITRAMFS, BASE_INITRAMFS)

    print("Fetching Alpine APKINDEX (main + community)...")
    idx = {}
    for repo in ("main", "community"):
        idx.update(parse_apkindex(repo))

    with tempfile.TemporaryDirectory(prefix="silica-initrd-") as tmp:
        print("Extracting base Alpine initramfs...")
        with open(BASE_INITRAMFS, "rb") as f:
            base_cpio = gzip.decompress(f.read())
        extract_cpio_newc(base_cpio, tmp)

        for pkg in WANTED_PKGS:
            if pkg not in idx:
                print(f"  [skip] {pkg} not found in index")
                continue
            ver, repo = idx[pkg]
            url = f"{MIRROR}/{repo}/{ARCH}/{pkg}-{ver}.apk"
            print(f"  [apk] {pkg}-{ver} ({repo})")
            apk_bytes = fetch(url)
            extract_apk(apk_bytes, tmp)

        # Install BusyBox applets symlinks if missing
        os.makedirs(os.path.join(tmp, "etc"), exist_ok=True)
        os.makedirs(os.path.join(tmp, "root"), exist_ok=True)
        with open(os.path.join(tmp, "etc/os-release"), "w") as f:
            f.write(
                'NAME="Alpine Linux (Silica ARM64)"\n'
                'ID=alpine\n'
                'VERSION_ID=3.21\n'
                'PRETTY_NAME="Alpine Linux 3.21 aarch64 on Silica Ring 0 DBT"\n'
            )
        with open(os.path.join(tmp, "etc/hostname"), "w") as f:
            f.write("silica-arm64\n")
        with open(os.path.join(tmp, "etc/passwd"), "w") as f:
            f.write("root:x:0:0:root:/root:/bin/bash\n")
        with open(os.path.join(tmp, "etc/group"), "w") as f:
            f.write("root:x:0:\n")
        with open(os.path.join(tmp, "root/.bashrc"), "w") as f:
            f.write(
                'export PS1="\\[\\e[1;36m\\]silica-arm64\\[\\e[0m\\]:\\[\\e[1;33m\\]\\w\\[\\e[0m\\]# "\n'
                'alias ll="ls -la"\n'
            )

        init_path = os.path.join(tmp, "init")
        with open(init_path, "w") as f:
            f.write(INIT_SCRIPT)
        os.chmod(init_path, 0o755)

        os.makedirs(os.path.join(tmp, "bin"), exist_ok=True)
        shell_wrapper = os.path.join(tmp, "bin/silica-shell")
        with open(shell_wrapper, "w") as f:
            f.write(
                "#!/bin/sh\n"
                "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
                "export HOME=/root\n"
                "export TERM=linux\n"
                "export PS1='\\[\\e[1;36m\\]silica-arm64\\[\\e[0m\\]:\\[\\e[1;33m\\]\\w\\[\\e[0m\\]# '\n"
                "cd /root 2>/dev/null || cd /\n"
                "echo '<6>[silica-shell] starting on '$(tty 2>&1) >/dev/kmsg\n"
                "if [ -x /bin/bash ] && /bin/bash -c true 2>/dev/null; then\n"
                "    exec /bin/bash --rcfile /root/.bashrc -i\n"
                "fi\n"
                "exec /bin/sh -i\n"
            )
        os.chmod(shell_wrapper, 0o755)

        print("Packing custom initramfs (gzip level 6)...")
        cpio_out = pack_cpio_newc(tmp)
        gz_out = gzip.compress(cpio_out, compresslevel=6)
        with open(OUT_INITRAMFS, "wb") as f:
            f.write(gz_out)
        print(f"Done! {OUT_INITRAMFS}: {len(gz_out) / (1024 * 1024):.2f} MiB (uncompressed {len(cpio_out) / (1024 * 1024):.2f} MiB)")


if __name__ == "__main__":
    main()
