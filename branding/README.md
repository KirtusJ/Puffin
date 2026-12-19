# Puffin identity

![Puffin, a robotic seabird in profile with a luminous red optical lens](puffin.png)

The [square mark](emblem.png) is 960 × 960. The wordmark above is 1920 × 640. Both use original Bézier outlines, a segmented bill, a metal shell and a red optical assembly.

[Relief 0.1.0](https://github.com/KirtusJ/pcp-os/tree/181b7fce1d4117778918cec441925fda9271fabf/store/engines/relief) provides the CPU lighting model. The [Puffin surface renderer](mark.rs) uses Relief's 512 × 512 height field, averages neighboring light samples and rasterizes layered paths into a PCP-OS framebuffer with subpixel coverage. The [curve compiler](paths.cjs) supplies edge lists. The guest performs all shading, compositing, sampling and lettering. The [exporter](png.cjs) checks each frame against both a guest checksum and a complete render on the Windows host before copying the active rectangle to a lossless PNG. Both executions share the renderer. This checks transport and agreement, with no independent aesthetic validation.

## Reproduction

Use the pinned Relief tree, Rust with the Windows x86-64 and x86_64-unknown-none libraries, LLVM clang and lld, the Windows SDK, Node 26, Python with pyfatfs and a provisioned [research guest](../integrations/README.md). The build assumes these commands are on PATH. In PowerShell at the repository root, set the three paths to your installation.

~~~powershell
$paths = @{
    Relief = "D:/pcp-os/store/engines/relief"
    Vm = $env:PCP_VM
    Kernel32 = $env:KERNEL32_LIB
}
./branding/build.ps1 @paths
./branding/build.ps1 @paths -Guest
python integrations/guest.py $env:PCP_VM --art
~~~

The test writes to `out/brand/`. Compare the [recorded run](trial.json) and both PNGs. The square export omits the lettering layer entirely. A first pass let a narrow white stroke into the right edge of the square, which an image transport checksum alone could not detect.
