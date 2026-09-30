#!/usr/bin/env bash
# Render crates/tendril-ui/ui/tendril-icon.svg to the PNG/ICO assets the app
# and bundler use. macOS only (renders through AppKit's SVG support); needs
# ImageMagick for the Windows .ico.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UI="$ROOT/crates/tendril-ui/ui"
SVG="$UI/tendril-icon.svg"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

render() { # <size> <out.png>
    swift - "$SVG" "$1" "$2" <<'SWIFT'
import AppKit
let args = CommandLine.arguments
let size = Int(args[2])!
guard let image = NSImage(contentsOf: URL(fileURLWithPath: args[1])) else {
    fatalError("could not load \(args[1])")
}
let rep = NSBitmapImageRep(
    bitmapDataPlanes: nil, pixelsWide: size, pixelsHigh: size,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
    colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
NSGraphicsContext.current?.imageInterpolation = .high
image.draw(in: NSRect(x: 0, y: 0, width: size, height: size))
NSGraphicsContext.restoreGraphicsState()
try! rep.representation(using: .png, properties: [:])!
    .write(to: URL(fileURLWithPath: args[3]))
SWIFT
}

echo "==> Rendering PNGs from $(basename "$SVG")..."
render 1024 "$UI/tendril-icon-1024.png"
render 128 "$UI/tendril-icon-128.png"

echo "==> Building tendril.ico..."
for s in 16 24 32 48 64 128 256; do
    render "$s" "$TMP/icon-$s.png"
done
magick "$TMP"/icon-{16,24,32,48,64,128,256}.png "$UI/tendril.ico"

echo "==> Done"
