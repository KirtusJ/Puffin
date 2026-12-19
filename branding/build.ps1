param([Parameter(Mandatory)][string]$Relief, [Parameter(Mandatory)][string]$Vm,
      [Parameter(Mandatory)][string]$Kernel32, [switch]$Guest)
$ErrorActionPreference='Stop'
$out=Join-Path (Split-Path $PSScriptRoot) 'out/brand'
New-Item -ItemType Directory -Force $out | Out-Null
Push-Location $out
try {
    Copy-Item "$PSScriptRoot/mark.rs" .
    & node "$PSScriptRoot/paths.cjs"
    if ($LASTEXITCODE) { throw 'curves' }
    $target=if ($Guest) {'x86_64-unknown-none'}else{'x86_64-pc-windows-msvc'}
    $opt=@('--edition=2021','--target',$target,'-Copt-level=3','-Cpanic=abort','-Ccodegen-units=1',
        '-Crelocation-model=static','-Ccode-model=large','-Coverflow-checks=yes')
    & rustc @opt --crate-type=rlib --crate-name=relief "$Relief/src/lib.rs" -o librelief.rlib
    if ($LASTEXITCODE) { throw 'Relief' }
    & rustc @opt --crate-type=staticlib --extern relief=librelief.rlib mark.rs -o mark.a
    if ($LASTEXITCODE) { throw 'renderer' }
    if ($Guest) {
        & clang --target=x86_64-unknown-none-elf -mno-sse -mno-sse2 -mno-red-zone -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -mcmodel=large -O2 -c "$PSScriptRoot/guest.c" -o guest.o
        if ($LASTEXITCODE) { throw 'guest' }
        & lld -flavor gnu -m elf_x86_64 --gc-sections -T "$Vm/guest.ld" guest.o mark.a -o PUFFIN.ELF
        if ($LASTEXITCODE) { throw 'link' }
    } else {
        & clang -target x86_64-pc-windows-msvc -ffreestanding -fno-stack-protector -O2 -c "$PSScriptRoot/host.c" -o host.obj
        if ($LASTEXITCODE) { throw 'host' }
        & lld -flavor link /nodefaultlib /subsystem:console /entry:entry /machine:x64 /opt:ref /out:mark.exe host.obj mark.a $Kernel32
        if ($LASTEXITCODE) { throw 'link' }
        & .\mark.exe
        if ($LASTEXITCODE) { throw 'host comparison' }
    }
} finally { Pop-Location }
