#!/usr/bin/env bash
set -euo pipefail

QEMU_BIN="${QEMU_BIN:-/nix/store/y5lw20ymidqg7x3q6f23vkf734id7fmr-qemu-11.1.1/bin/qemu-system-x86_64}"
OVMF_CODE="${OVMF_CODE:-/nix/store/y5lw20ymidqg7x3q6f23vkf734id7fmr-qemu-11.1.1/share/qemu/edk2-x86_64-code.fd}"
OVMF_VARS_SRC="${OVMF_VARS_SRC:-/nix/store/y5lw20ymidqg7x3q6f23vkf734id7fmr-qemu-11.1.1/share/qemu/edk2-i386-vars.fd}"
OVMF_VARS="target/ovmf_vars.fd"

if [ ! -f target/esp/EFI/BOOT/BOOTX64.EFI ]; then
  bash scripts/build-uefi.sh
fi

cp -f "$OVMF_VARS_SRC" "$OVMF_VARS"
chmod u+w "$OVMF_VARS"

ACCEL_ARGS=()
if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
  ACCEL_ARGS=(-enable-kvm -cpu host)
else
  ACCEL_ARGS=(-cpu Haswell)
fi

DISPLAY_ARGS=(-vga std -display none)
if [ "${GUI:-0}" = "1" ]; then
  DISPLAY_ARGS=(-vga std)
fi

NVME_ARGS=()
if [ "${NVME:-1}" = "1" ]; then
  if [ ! -f target/nvme-disk.img ]; then
    truncate -s 64M target/nvme-disk.img
  fi
  NVME_ARGS=(-drive id=nvme0,if=none,format=raw,file=target/nvme-disk.img -device nvme,drive=nvme0,serial=SILICA01)
fi

NET_ARGS=(-net none)
if [ "${NET:-1}" = "1" ]; then
  NET_ARGS=(-netdev user,id=net0 -device e1000,netdev=net0)
fi

rm -f target/serial.log
if [ "${INTERACTIVE:-0}" = "1" ]; then
  exec "$QEMU_BIN" \
    "${ACCEL_ARGS[@]}" \
    -machine q35 \
    -smp "${SMP:-2}" \
    -m "${MEM:-8G}" \
    "${NET_ARGS[@]}" \
    "${DISPLAY_ARGS[@]}" \
    "${NVME_ARGS[@]}" \
    -serial mon:stdio \
    -drive if=pflash,format=raw,readonly=on,file="$OVMF_CODE" \
    -drive if=pflash,format=raw,file="$OVMF_VARS" \
    -drive format=raw,file=fat:rw:target/esp
fi

timeout "${TIMEOUT_SECS:-15}" "$QEMU_BIN" \
  "${ACCEL_ARGS[@]}" \
  -machine q35 \
  -smp "${SMP:-2}" \
  -m "${MEM:-8G}" \
  "${NET_ARGS[@]}" \
  "${DISPLAY_ARGS[@]}" \
  "${NVME_ARGS[@]}" \
  -serial file:target/serial.log \
  -drive if=pflash,format=raw,readonly=on,file="$OVMF_CODE" \
  -drive if=pflash,format=raw,file="$OVMF_VARS" \
  -drive format=raw,file=fat:rw:target/esp \
  2>/dev/null || true

cat target/serial.log
