[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Path,
    [Parameter(Mandatory=$true)][string]$Operator,
    [string]$ServiceAccount
)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath($Path)
$repo = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
if ($root -notmatch '^[A-Za-z]:\\.' -or $root -eq $repo -or
    $repo.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase) -or
    $root.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a dedicated local directory outside the repository.'
}
$parent = [IO.DirectoryInfo]::new([IO.Path]::GetDirectoryName($root))
if (!$parent.Exists) { throw 'The parent directory must already exist.' }
while ($parent) {
    if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Reparse point in parent path.' }
    $parent = $parent.Parent
}
$identity = [Security.Principal.WindowsIdentity]::GetCurrent().User
$operatorSid = ([Security.Principal.NTAccount]::new($Operator)).Translate([Security.Principal.SecurityIdentifier])
if ($identity -ne $operatorSid) { throw 'Run this command as the named operator.' }
$acl = [Security.AccessControl.DirectorySecurity]::new()
$acl.SetAccessRuleProtection($true, $false)
$acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
    $operatorSid, 'FullControl', 'ContainerInherit,ObjectInherit', 'None', 'Allow'))
if ($ServiceAccount) {
    $sid = ([Security.Principal.NTAccount]::new($ServiceAccount)).Translate([Security.Principal.SecurityIdentifier])
    if ($sid -eq $operatorSid -or $sid.Value -match '^S-1-(1-0|5-11|5-32-.*)$') {
        throw 'Use an individual service account distinct from the operator.'
    }
    $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
        $sid, 'Modify', 'ContainerInherit,ObjectInherit', 'None', 'Allow'))
}
if (!(Test-Path -LiteralPath $root)) {
    if ($PSVersionTable.PSVersion.Major -ge 7) {
        [IO.FileSystemAclExtensions]::Create([IO.DirectoryInfo]::new($root), $acl)
    } else {
        [IO.Directory]::CreateDirectory($root, $acl) | Out-Null
    }
}
$item = Get-Item -LiteralPath $root -Force
if (!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Expected a normal directory.'
}
$current = Get-Acl -LiteralPath $root
$access = [Security.AccessControl.AccessControlSections]::Access
if ($current.GetOwner([Security.Principal.SecurityIdentifier]) -ne $operatorSid -or
    $current.GetSecurityDescriptorSddlForm($access) -ne $acl.GetSecurityDescriptorSddlForm($access)) {
    throw 'Directory ACL differs. Existing permissions were left intact.'
}
Write-Output 'Private directory verified.'
