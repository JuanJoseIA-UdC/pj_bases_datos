# scripts/validar_entrega.ps1
$projectRoot = Split-Path -Parent $PSScriptRoot
$envPath = Join-Path $projectRoot '.env'
$schemaPath = Join-Path $projectRoot 'sql/schema.sql'
$pruebasPath = Join-Path $projectRoot 'sql/pruebas_schema.sql'

Write-Host "=== Validando conexión con Neon PostgreSQL ===" -ForegroundColor Cyan

if (-not (Test-Path -LiteralPath $envPath)) {
    Write-Error "No se encontró el archivo .env. Copie .env.example como .env y agregue su DATABASE_URL."
    exit 1
}

# Cargar variables del .env
Get-Content -LiteralPath $envPath | ForEach-Object {
    if ($_ -match '^([^#=]+)=(.*)$') {
        [System.Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim())
    }
}

$dbUrl = [System.Environment]::GetEnvironmentVariable("DATABASE_URL")

Write-Host "Ejecutando esquema y pruebas..." -ForegroundColor Yellow
psql "$dbUrl" -f "$schemaPath"
if ($LASTEXITCODE -ne 0) { Write-Error "Error en schema.sql"; exit 1 }

psql "$dbUrl" -f "$pruebasPath"
if ($LASTEXITCODE -ne 0) { Write-Error "Error en pruebas_schema.sql"; exit 1 }

Write-Host "=== Validación exitosa en Neon ===" -ForegroundColor Green
