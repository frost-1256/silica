# Silica プラガブル HAL アーキテクチャ設計書

> **設計コンセプト**: **OpenCore + Lilu ファミリー（WhateverGreen / VirtualSMC / CPUFriend / VoodooPS2 / AppleALC）の役割を、macOS 側を一切改造せずに Ring 0 `#![no_std]` Rust だけで実現する**。

---

## 1. 全体アーキテクチャ

macOS 15.5（ARM64e）側には **常に同一の Apple Silicon 仮想ハードウェア（`AppleParavirtGPU` / `VirtIO` / `PSCI` / `AppleSMC` 等）** だけを見せ、ホスト側（ThinkPad 実機 / QEMU VM / 将来の他 PC）の差異はすべて Ring 0 モニタ内の **共通フロントエンド + 差し替え可能バックエンド（HAL トレイト）** で吸収する。

```mermaid
flowchart TB
    subgraph Guest["ARM64e macOS 15.5 (完全無改造 / 純正 kext)"]
        G_GPU["WindowServer / Metal / AppleParavirtGPU"]
        G_PWR["XNU PM / PSCI / AppleSMC / Battery"]
        G_IN["VirtIO Keyboard & Pointer"]
        G_BLK["VirtIO Block"]
        G_NET["VirtIO Net"]
        G_AUD["Virtual Audio"]
    end

    subgraph Frontend["Ring 0 共通フロントエンド (ホスト非依存, #![no_std])"]
        F_GPU["pv_gpu + metal_frontend + air-ir (MTLB/AIR -> 共通IR)"]
        F_PWR["power_frontend (PSCI / SMC キー / バッテリー・温度通知)"]
        F_IN["virtio_input (統一イベントキュー + 座標正規化)"]
        F_BLK["virtio_blk (セクタ変換 + バウンスキャッシュ)"]
        F_NET["virtio_net (L2 フレームリング)"]
        F_AUD["audio_frontend (PCM リング)"]
    end

    subgraph HAL["プラガブル HAL トレイト (PCI ID 自動検出 / config.toml 指定)"]
        H_GPU["GpuBackend"]
        H_PWR["PowerBackend"]
        H_IN["InputBackend"]
        H_BLK["BlockBackend"]
        H_NET["NetBackend"]
        H_AUD["AudioBackend"]
    end

    subgraph Backends["差し替えバックエンド (100% クリーンルーム Rust)"]
        B_GPU["intel-xe2 (Arc 130V) | virtio-gpu (VM) | sw-metal | (将来) amd-rdna"]
        B_PWR["acpi-x86 (ACPI+HWP+ThinkPad EC) | qemu-vm"]
        B_IN["i8042-ps2 (TrackPoint済) | i2c-hid | xhci-usb | qemu-virtio"]
        B_BLK["nvme | usb-msc | qemu-virtio"]
        B_NET["e1000 | usb-ecm | qemu-virtio"]
        B_AUD["intel-hda | null"]
    end

    G_GPU --> F_GPU --> H_GPU --> B_GPU
    G_PWR --> F_PWR --> H_PWR --> B_PWR
    G_IN --> F_IN --> H_IN --> B_IN
    G_BLK --> F_BLK --> H_BLK --> B_BLK
    G_NET --> F_NET --> H_NET --> B_NET
    G_AUD --> F_AUD --> H_AUD --> B_AUD
```

### 設計の絶対原則
1. **100% クリーンルーム `#![no_std]` Rust（AGPL-3.0-or-later）**：外部 OS（Linux/Mesa）やサードパーティ GPLv2 コードへの依存ゼロ。UEFI から直起動し、x86_64 `CR3` ハードウェアシャドウ MMU を Ring 0 で直接操る優位性を維持する。
2. **ゼロアロケーション & 割り込み安全**：すべての HAL トレイトはヒープ確保不要（固定長バッファ・静的ステート）、再入禁止（`AtomicBool` ロック時は即 `false` を返してフォールバック）。
3. **実機 Readback 自己検証ゲート**：各バックエンドの機能（2D Fill / 2D Copy / 3D Solid / 3D Tex / 3D Blend / A8 / GOP Scanout / HWP 等）は初期化時にハードウェア検証を通過したものだけ有効化し、失敗時は自動で安全なフォールバックへ退避する。
4. **破壊的ハードウェア操作の禁止**：UEFI GOP 低位 GGTT (`< 0x1000_0000`) や稼働中 Display Pipe レジスタへの書き込み、未検証の EC 書き込みは禁止。

---

## 2. サブシステム別 HAL トレイト設計

### 2.1 `GpuBackend`（WhateverGreen 相当）

現在の `pv_gpu.rs` / `metal_sw.rs` / `intel_xe.rs` / `xe2_3d.rs` / `xe2-airc` を **フロントエンド（Metal/ParavirtGPU デコーダ + `air-ir` 共通 IR）** と **バックエンド（`GpuBackend`）** に分離する。

```rust
pub struct GpuCaps {
    pub blt_fill: bool,
    pub blt_copy: bool,
    pub draw_solid: bool,
    pub draw_textured: bool,
    pub draw_blend: bool,
    pub draw_a8_glyph: bool,
    pub direct_scanout: bool,
    pub custom_shaders: bool,
}

pub enum BlendMode { Replace, Premultiplied, Straight }
pub enum PixelFormat { Bgra8888, A8Unorm, Bgr10A2 }

pub trait GpuBackend {
    fn name(&self) -> &'static str;
    fn caps(&self) -> GpuCaps;

    /// 2D 塗りつぶし（RenderPass Clear / 不透明矩形）
    fn fill_rect(&self, dst: &GuestSurface<'_>, rect: Rect, color: u32) -> bool;

    /// 2D サーフェスコピー（Blit / 1:1 不透明テクスチャ）
    fn copy_rect(&self, src: &GuestSurface<'_>, dst: &GuestSurface<'_>, copy: CopyRect) -> bool;

    /// 3D 矩形描画（半透明ソリッド / スケーリング＆Tint 付きテクスチャ / A8 グリフ）
    fn draw_quad(&self, pass: &QuadDraw<'_>) -> bool;

    /// 最終フレームバッファへのスキャンアウト（失敗時は fb.rs の 64-bit 差分コピーへ退避）
    fn present_scanout(&self, src: &GuestSurface<'_>, dst_rect: Rect) -> bool;

    /// 共通 ShaderIr -> バックエンド固有シェーダバイナリ（Xe2 ISA / SPIR-V / RDNA 等）
    fn compile_ir(&self, ir: &ShaderIr) -> Result<BackendShaderHandle, CompileError>;
}
```

#### バックエンド構成
| バックエンド | 対象環境 | 役割 |
|---|---|---|
| `intel-xe2` | ThinkPad Lunar Lake (Arc 130V `8086:64A0`) / Battlemage | GuC v70 + 5-level PPGTT + `BCS0` + `RCS0` 3D + `xe2-airc` 機械語 |
| `virtio-gpu` | QEMU / KVM VM | VirtIO-GPU 2D/3D コマンド転送（ホスト GPU 連携の土台） |
| `sw-metal` | 全環境共通 | 常に動作するソフトウェア 2D/3D コンポジタ（最終フォールバック） |
| `amd-rdna` *(将来)* | AMD Radeon ノート/デスクトップ | PM4 コマンドリング + RDNA ISA バックエンド |

#### シェーダコンパイラ二層分離（`crates/air-ir` + バックエンドコード生成）
- **共通フロントエンド (`air-ir`)**：`MTLB` コンテナパーサ + LLVM Bitcode デコーダ + SSA `ShaderIr`（現在の `crates/xe2-airc/src/{mtlb.rs, bitcode.rs, ir.rs}` をそのまま昇格）
- **バックエンドコード生成**：
  - `xe2-backend`：`ShaderIr` → Intel Xe2 EU 128-bit 機械語（実装済み）
  - `spirv-backend` *(将来 / VM・Vulkan 連携用)*：`ShaderIr` → SPIR-V
  - `rdna-backend` *(将来)*：`ShaderIr` → AMD RDNA ISA

---

### 2.2 `PowerBackend`（VirtualSMC + CPUFriend + ECEnabler 相当）

実機ノート PC（ThinkPad Lunar Lake 等）の **発熱・ファン騒音・バッテリー表示・電源オフ/再起動** を解決する中核 HAL。

```rust
pub struct BatteryState {
    pub present: bool,
    pub ac_online: bool,
    pub charging: bool,
    pub percent: u8,         // 0..=100
    pub voltage_mv: u16,
    pub current_ma: i32,     // 放電時マイナス、充電時プラス
    pub remaining_mwh: u32,
    pub full_mwh: u32,
}

pub struct ThermalTelemetry {
    pub pkg_temp_c: i16,     // IA32_PACKAGE_THERM_STATUS から算出
    pub core_temp_c: i16,    // IA32_THERM_STATUS から算出
    pub pkg_power_mw: u32,   // MSR_PKG_ENERGY_STATUS 差分
    pub fan_rpm: Option<u16>,
}

pub enum PerfProfile { Efficiency, Balanced, Performance }

pub trait PowerBackend {
    fn name(&self) -> &'static str;

    /// システム終了（ACPI S5 / QEMU debug exit）
    fn shutdown(&self) -> !;

    /// ハードウェア再起動（ACPI Reset Reg / CF9 / i8042）
    fn reboot(&self) -> !;

    /// アイドル時の省電力待機（WFI/WFE 変換先：HLT / MWAIT C-State）
    fn idle_wait(&self, max_us: u32);

    /// CPU 電力/性能プロファイル（Intel HWP IA32_HWP_REQUEST の EPP 調整）
    fn set_perf_profile(&self, profile: PerfProfile);

    /// バッテリー状態取得（ACPI EC / SMBus）
    fn read_battery(&self) -> Option<BatteryState>;

    /// 温度・電力・ファン取得（CPU MSR + EC）
    fn read_thermal(&self) -> Option<ThermalTelemetry>;

    /// 画面輝度制御（0..=1000、将来的に eDP AUX / PWM バックライト）
    fn set_backlight(&self, permille: u16) -> bool;
}
```

#### バックエンド構成
1. **`acpi-x86`（実機 ThinkPad 向け）**：
   - **ACPI テーブル解析（UEFI RSDP → XSDT → FADT / MCFG / HPET）**：`PM1a_CNT_BLK` + `SLP_TYPa` による正常電源オフ、`RESET_REG` による確実な再起動。
   - **Intel HWP (`IA32_PM_ENABLE` / `IA32_HWP_CAPABILITIES` / `IA32_HWP_REQUEST`)**：
     - 起動時は `Performance`（EPP = `0x00`）で爆速ブート、デスクトップアイドル時は `Balanced`（EPP = `0x80`）〜`Efficiency`（EPP = `0xC0`）へ自動切替し、発熱とファン騒音を大幅削減。
   - **CPU 温度＆電力計測**：`MSR_TEMPERATURE_TARGET` + `IA32_PACKAGE_THERM_STATUS` + `MSR_PKG_ENERGY_STATUS`（すべて read-only MSR、安全＆高速）。
   - **アイドル省電力**：ARM64 `WFI` / `WFE` を x86_64 `STI; HLT`（または `MONITOR`/`MWAIT` C1E/C6）にマップして、ゲストアイドル時の CPU 消費電力を激減させる。
   - **ThinkPad EC 読み取り（read-only モードから段階導入）**：標準 ACPI EC ポート（`0x62` / `0x66`）経由でバッテリー残量・AC 状態・ファン回転数を読み取り、macOS の仮想 `AppleSMC` / 電源サービスへ反映。
2. **`qemu-vm`（QEMU / KVM VM 向け）**：
   - ACPI/QEMU 電源ポート（`0x604` / `0xB004`）による即終了、固定 AC 給電（100%）、`HLT` アイドル待機。

---

### 2.3 `InputBackend`（VoodooPS2 / VoodooI2C 相当）

```rust
pub enum InputEvent {
    Key { scancode: u16, pressed: bool },
    PointerRel { dx: i32, dy: i32, buttons: u8, wheel: i8 },
    PointerAbs { x: u32, y: u32, max_x: u32, max_y: u32, buttons: u8 },
}

pub trait InputBackend {
    fn name(&self) -> &'static str;
    fn init(&mut self) -> bool;
    /// 割り込み禁止・非ブロッキングで保留イベントを回収しリングへ投入
    fn poll(&mut self, emit: &mut dyn FnMut(InputEvent));
}
```
- **複数バックエンド同時稼働（最大 4 個）**：例）実機 ThinkPad では `i8042-ps2`（キーボード＋TrackPoint）と `i2c-hid`（タッチパッド）と `xhci-usb`（外付け USB マウス）を同時にポーリングし、共通の `virtio_input` リング（macOS 側）へ統合流送。

---

### 2.4 `BlockBackend` / `NetBackend` / `AudioBackend`

- **`BlockBackend`**：`read_blocks(lba, buf)` / `write_blocks(lba, buf)` / `flush()`
  - 実装：`nvme`（実機 SSD、マルチページ PRPs）、`usb-msc`（USB Live 起動時）、`virtio-blk-host`（QEMU VM）
- **`NetBackend`**：`poll_rx(buf)` / `tx(frame)` / `mac_addr()`（＋将来的に 802.11 生フレーム / チャネル切替 API）
  - 実装：`e1000`、`usb-ecm`（USB-C 有線/テザリング）、`virtio-net-host`（QEMU VM）、`intel-wifi`（実機 Intel BE201/AX211 等）
  - **ネイティブ Wi-Fi（`AirportItlwm` 相当）＆ AWDL 展望**：SIP 無効環境を前提に、macOS 側へ薄い ARM64e 仮想 `IO80211Controller` kext を載せて Ring 0 の `intel-wifi` バックエンドと直結（メニューバー Wi-Fi・SSID 切替・CoreLocation 対応）。さらに 802.11 Action Frame 送受信＋チャネル同期（Ch 6/44/149）＋ BLE ビーコンを実装すれば、公開解析済みの AWDL 仕様（OWL 等）ベースで AirDrop 連携まで射程に入る。
- **`AudioBackend`（AppleALC 相当）**：`configure(rate, channels)` / `submit_pcm(frames)`
  - 実装：`intel-hda`（実機 PCH HD Audio）、`null`（無音フォールバック）

---

### 2.5 `PlatformInfo` & 永続 NVRAM（OpenCore `PlatformInfo` / `VMA2` 制限緩和）

ARM64e macOS 15.5 は `VMA2`（`VirtualMac2,1`）専用カーネルキャッシュで起動するため、カーネルが依存する SoC ペリフェラルノード（`arm-io` / `aic` / `virtio-*` / `paravirt-gpu`）は `VMA2` 互換を維持しつつ、**永続識別子・NVRAM・ユーザー空間向けモデル情報** を OpenCore の `PlatformInfo` と同様に管理する。

```rust
pub struct PlatformIdentity {
    pub ecid: u64,                     // 一意・永続 ECID (macOS 15 VM iCloud サインイン要件)
    pub hardware_uuid: [u8; 16],       // IOPlatformUUID
    pub serial_number: [u8; 16],       // IOPlatformSerialNumber
    pub mlb: [u8; 20],                 // Board Serial / MLB
    pub mac_address: [u8; 6],          // 固定 Ethernet MAC (VirtIO-Net)
    pub gpu_display_name: [u8; 32],    // Metal デバイス表示名 (例: "Intel Arc 130V (Xe2)")
    pub hide_vmm_flag: bool,           // ユーザー空間向け VM 判定フラグ調整 (任意・実験)
}

pub trait NvramBackend {
    fn load(&self, key: &str, out: &mut [u8]) -> Option<usize>;
    fn save(&mut self, key: &str, val: &[u8]) -> bool;
    fn sync(&mut self) -> bool; // ESP 上の nvram.bin へ永続化
}
```

#### 現実的な到達範囲と技術的境界
- **解決できる範囲**：
  - 起動ごとに識別子が変わる問題（ESP 上の永続 NVRAM により同一マシンとして維持）
  - macOS 15 Sequoia 公式の `VirtualMac2,1` 向け iCloud 連携要件（一意 `ECID` + 永続 UUID + ネットワーク）
  - アプリ側のローカル VM 判定・表示名・ハードウェア情報整備
- **技術的境界（明記）**：
  - 実機 Mac の Secure Enclave（`SEP`）ハードウェア秘密鍵によるサーバー側 Device Attestation はローカル識別子設定のみでは代替できないため、カーネルが壊れる無理な ADT 丸替え（`VMA2` → 実機 `Mac14,x` SoC 置換）は行わず、安全なハイブリッド方針をとる。

---

### 2.6 ARM64e 動的 kext 注入（OpenCore `Kernel -> Add` 相当）

ディスク上の macOS（SSV / システムボリューム）を一切書き換えず、起動時に `boot-uefi` + `macho-adt` がメモリ上の **`MH_FILESET` カーネルキャッシュ（`kernelcache`）へ ARM64e `.kext` をオンザフライ注入** する仕組み。

#### 注入パイプライン（`crates/macho-adt/src/kext_inject.rs` 予定）
1. **ロード**：ESP の `/EFI/Silica/Kexts/<Name>.kext/` から `Contents/Info.plist` と ARM64e Mach-O バイナリ（`Contents/MacOS/<Exec>`）を読み込む。
2. **メモリ配置**：展開済み `kernelcache` の末尾アライン領域（16 KiB 境界）へ kext の各セグメント（`__TEXT`, `__DATA_CONST`, `__DATA`, `__LINKEDIT`）を配置し、親 `MH_FILESET` の `LC_FILESET_ENTRY` にエントリを追記。
3. **動的リンク & ARM64e PAC 署名**：
   - XNU 本体および既存プリリンク済み KPI（`com.apple.kpi.iokit`, `com.apple.iokit.IO80211Family` 等）のシンボルテーブルから未解決シンボルを解決。
   - `LC_DYLD_CHAINED_FIXUPS` / 外部リロケーションを解決し、`arm64e` の PAC ポインタ署名（IA/DA キー）を自前 DBT (`dbt-arm64e`) と整合する鍵で付与。
4. **`__PRELINK_INFO` XML 追記**：`Info.plist` に `_PrelinkExecutableLoadAddr` / `_PrelinkExecutableSize` / `_PrelinkKmodInfo` 等を付与して `__PRELINK_INFO.__info` セクションへ追記し、XNU の `OSKext` ローダに通常プリリンク kext として認識させる。
5. **署名・AMFI 整合**：`boot-args`（`amfi_get_out_of_my_way=1` 等）＋既存 `config.rs` のカーネルパッチ機構で安全にロードを許可（SIP 緩和前提）。

#### 主な用途
- **`SilicaWiFi.kext`（`AirportItlwm` の Ring 0 バックエンド版）**：Ring 0 の `intel-wifi` バックエンドを macOS ネイティブ `IO80211Controller` として公開（メニューバー Wi-Fi・SSID 選択・CoreLocation・将来 AWDL）。
- **`SilicaSMC.kext`（VirtualSMC 相当）**：Ring 0 の `PowerBackend` からバッテリー残量・温度・ファン回転数を macOS 電源管理へ直結。
- **`SilicaAudio.kext`（AppleALC 相当）**：Ring 0 の `intel-hda` バックエンドを CoreAudio へ公開。

---

## 3. OpenCore スタイル `config.toml` 連携

既存の `crates/macho-adt/src/config.rs` を拡張し、自動検出（`auto`）をデフォルトとしつつトラブルシュートやベンチマーク用に明示指定できるようにする。

```toml
[hal.gpu]
backend = "auto"          # "auto" | "intel-xe2" | "virtio-gpu" | "sw-metal"
enable_bcs = true
enable_rcs_3d = true
enable_air_compiler = true
fast_test_timeout_ms = 2000

[hal.power]
backend = "auto"          # "auto" | "acpi-x86" | "qemu-vm"
hwp_boot_profile = "performance"
hwp_runtime_profile = "balanced"
enable_ec_battery = true
enable_mwait_idle = true

[hal.input]
backends = ["i8042-ps2", "i2c-hid", "xhci-usb", "qemu-virtio"]

[hal.storage]
backend = "auto"          # "auto" | "nvme" | "usb-msc" | "qemu-virtio"

[platform_info]
ecid = "auto-persist"     # 初回生成して ESP/EFI/Silica/nvram.bin に永続保存
hardware_uuid = "auto-persist"
serial_number = "auto-persist"
mac_address = "auto-persist"
gpu_display_name = "Intel Arc 130V (Xe2)"
hide_vmm_flag = false     # true でユーザー空間向け VM フラグ緩和を試行（実験）

[[kernel.add]]
bundle = "SilicaWiFi.kext"
plist = "Contents/Info.plist"
executable = "Contents/MacOS/SilicaWiFi"
enabled = false           # Phase F 以降で有効化
```

---

## 4. ディレクトリ配置案（段階的移行）

```text
crates/
  air-ir/                 # 共通フロントエンド: MTLB / LLVM Bitcode -> ShaderIr (GPU非依存)
  xe2-airc/               # Intel Xe2 EU 128-bit コード生成 (air-ir に依存)
  monitor/src/
    hal/
      mod.rs              # GpuBackend / PowerBackend / InputBackend / BlockBackend / NetBackend トレイト定義
      gpu/
        mod.rs            # PCI 自動検出 + フォールバックルータ
        intel_xe2.rs      # 実機 Intel Arc 130V (現 intel_xe.rs + xe2_3d.rs)
        virtio_gpu.rs     # QEMU / VM 用 VirtIO-GPU バックエンド
        sw_metal.rs       # ソフトウェアフォールバック
      power/
        mod.rs            # PSCI / SMC フロントエンド + 自動選択
        acpi_x86.rs       # 実機 ACPI + Intel HWP + MSR 温度 + ThinkPad EC
        qemu_vm.rs        # QEMU 用電源バックエンド
      input/
        mod.rs            # virtio-input フロントエンド + 統合イベントキュー
        i8042_ps2.rs      # ThinkPad キーボード & TrackPoint (稼働済み)
        i2c_hid.rs        # タッチパッド (将来)
        xhci_usb.rs       # 外付け USB 入力 (将来)
```

---

## 5. 段階的実装ロードマップ

| Phase | 対象 | ゴール |
|---|---|---|
| **Phase A** | `PowerBackend` (`acpi-x86` + `qemu-vm`) | UEFI RSDP→FADT 解析による確実な Shutdown/Reboot + Intel HWP 省電力/温度取得 + `WFI→HLT` 省電力化（実機の発熱・ファン音を即改善） |
| **Phase B** | `GpuBackend` 抽象化 + `air-ir` 分離 | `metal_sw.rs` から直接 `intel_xe` を呼ぶ密結合を解消し、`GpuBackend` トレイト経由に統一＋`virtio-gpu` バックエンド追加（VM と実機で共通テスト可能に） |
| **Phase C** | ThinkPad EC バッテリー / 仮想 SMC 連携 + `PlatformInfo` 永続 NVRAM | `PowerBackend::read_battery()` / `read_thermal()` の macOS 連携＋ESP 永続 `ECID`/UUID/MAC/NVRAM 導入 |
| **Phase D** | `InputBackend` 拡張（`i2c-hid` / `xhci-usb`） | TrackPoint に加えて ThinkPad タッチパッド・外付け USB マウス/キーボードを統一対応 |
| **Phase E** | `RCS0` コマンドバッチ化 + `air-ir` 拡張 | 1レンダーパス一括バッチ投入による 60fps 化、分岐/ループ・ブラー系シェーダ対応 |
| **Phase F** | ARM64e 動的 kext 注入 + `SilicaWiFi.kext` / AWDL | `macho-adt` での `MH_FILESET` オンザフライ注入（`[[kernel.add]]`）＋ Ring 0 `intel-wifi` 連携（ネイティブ `IO80211`・将来 OWL ベース AWDL） |
