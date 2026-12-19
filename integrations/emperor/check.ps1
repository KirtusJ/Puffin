# Independent black-box tests. Production use calls empfold directly.
param([Parameter(Mandatory)][string] $Runner, [switch] $Exhaustive)
$ErrorActionPreference = 'Stop'
$Runner = (Resolve-Path -LiteralPath $Runner).ProviderPath
$update = Join-Path $PSScriptRoot 'update.emp'
$finish = Join-Path $PSScriptRoot 'finish.emp'
$sample = [IO.Path]::GetTempFileName()
$total = 0

function Test-PuffinFold {
    param([byte[]] $Data, [int] $Budget, [int] $Status = 0)
    [IO.File]::WriteAllBytes($sample, $Data)
    $row = & $Runner $update $finish $sample 4 $Budget
    $code = $LASTEXITCODE
    $parsed = $row | ConvertFrom-Json
    if ($null -eq $parsed -or $parsed.calls -gt $parsed.limit) { throw 'bad report' }
    if ($Status -ne 0) {
        if ($code -eq 0 -or $parsed.value -ne '' -or $parsed.output -ne '') { throw 'published on failure' }
        if ($Status -gt 0 -and $parsed.status -ne $Status) { throw $row }
    } else {
        $tally = [long[]]::new(6)
        $ideal = 1,2,2,1
        for ($i=0; $i -lt $Data.Length; $i+=4) {
            $matchesAll = $true
            for ($j=0; $j -lt 4; $j++) {
                $d = $Data[$i+$j]
                if ($d -eq 0) { $tally[5]++ }
                if ($d -eq $ideal[$j]) { $tally[$j+1]++ } else { $matchesAll = $false }
            }
            if ($matchesAll) { $tally[0]++ }
        }
        $expected = [byte[]]::new(56)
        [Buffer]::BlockCopy($tally, 0, $expected, 0, 48)
        [BitConverter]::GetBytes([int]($Data.Length/4)).CopyTo($expected,52)
        $hex = [BitConverter]::ToString($expected).Replace('-','')
        if ($code -ne 0 -or $parsed.status -ne 0 -or $parsed.phase -ne 6 -or
            $parsed.accepted -ne $Data.Length -or $parsed.value -ne [string]$tally[0] -or
            $parsed.output -ne $hex -or [int]$parsed.steps -ne $Budget -or [int]$parsed.left -ne 0) {
            throw "disagreement for $($Data.Length) bytes $row"
        }
    }
    $script:total++
}

function Test-PuffinSample {
    param([byte[]] $Data)
    $n = $Data.Length / 4
    $cost = 8 + 45*$n + 41*[math]::Ceiling($n/48)
    Test-PuffinFold $Data $cost
    Test-PuffinFold $Data ($cost-1) 32
}

try {
    Test-PuffinSample ([IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'vector.bin')))
    Test-PuffinFold ([byte[]]::new(0)) 999 37
    foreach ($n in 1,2,3,193) { Test-PuffinFold ([byte[]]::new($n)) 9999 -1 }
    $all = [Collections.Generic.List[byte]]::new()
    foreach ($a in 0..2) { foreach ($b in 0..2) { foreach ($c in 0..2) { foreach ($d in 0..2) {
        $data = [byte[]]($a,$b,$c,$d)
        Test-PuffinSample $data
        $all.AddRange($data)
    } } } }
    Test-PuffinSample ($all.ToArray())
    $rng = [Random]::new(2119)
    foreach ($n in 47,48,49,96,97,168,511,16385) {
        $data = [byte[]]::new(4*$n)
        for ($i=0; $i -lt $data.Length; $i++) { $data[$i]=$rng.Next(3) }
        Test-PuffinSample $data
    }
    $bad = if ($Exhaustive) { 3..255 } else { 3,4,128,255 }
    foreach ($j in 0..3) {
        foreach ($byte in $bad) {
            $data = [byte[]](@(1,2,2,1)*49)
            $data[192+$j] = $byte
            Test-PuffinFold $data 9999 37
        }
    }
    $dir = Join-Path $PSScriptRoot '../../transformer/evidence/recall'
    if (Test-Path -LiteralPath $dir) {
        foreach ($f in (Get-ChildItem -LiteralPath $dir -Filter '*.bin')) {
            Test-PuffinSample ([IO.File]::ReadAllBytes($f.FullName))
        }
    }
    $finish = Join-Path $PSScriptRoot 'group36.emp'
    foreach ($n in 0,1,35,37,48) {
        Test-PuffinFold ([byte[]](@(1,2,2,1)*$n)) 9999 37
    }
    foreach ($v in 0,1,2) {
        Test-PuffinFold ([byte[]](@(1,$v,2,1)*36)) 1712
    }
    if (Test-Path -LiteralPath $dir) {
        foreach ($f in (Get-ChildItem -LiteralPath $dir -Filter '*.bin')) {
            $frame,$key=$f.BaseName.Split('-',2)
            $source=Get-Content -Raw -LiteralPath (Join-Path $dir "$frame-ownership.json") | ConvertFrom-Json
            $group=$source.groups.$key
            $bytes=[IO.File]::ReadAllBytes($f.FullName)
            if ((Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash -ne $group.sha256) { throw 'ID' }
            Test-PuffinFold $bytes 1712
            Test-PuffinFold $bytes 1711 32
            $r = (& $Runner $update $finish $f.FullName 4 1712) | ConvertFrom-Json
            $hits=0
            foreach ($offset in 8,16,24,32) {
                $hits += [Convert]::ToInt32($r.output.Substring(2*$offset,2),16)
            }
            if ($LASTEXITCODE -or $hits -ne $group.correct -or $r.value -ne [string]$group.complete) {
                throw 'Emperor disagreed with reference'
            }
        }
    }
    Write-Output "$total fold checks passed"
} finally {
    Remove-Item -LiteralPath $sample
}
