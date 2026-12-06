$ErrorActionPreference = "Stop"

$ProviderId = "llama-swap"
$BaseUrl    = "http://127.0.0.1:8080/v1"
$ApiKey     = "local"
$ModelName  = "local-fast"

Write-Host ">>> 正在向 Magpie 注册本地网关 ($ProviderId)..." -ForegroundColor Cyan

# 1. 如已存在同名提供商则先移除，保证脚本可重复执行（避免生成 llama-swap-2）
$ErrorActionPreference = "Continue"
magpie.com provider rm $ProviderId 2>$null | Out-Null
$ErrorActionPreference = "Stop"

# 2. 添加自定义 OpenAI 兼容提供商
magpie.com provider add $ProviderId `
    id=$ProviderId `
    url=$BaseUrl `
    key=$ApiKey `
    models=$ModelName

# 3. 配置上下文上限（匹配 -c 32768 -np 2 -kvu 统一缓存池）并标记为免费模型
magpie.com provider set $ProviderId context=64k free=yes

# 4. 限制并发上限为 2（与 llama-server 的 -np 2 对齐）
magpie.com provider account-concurrency $ProviderId $ApiKey 2

# 5. 标记为仅本机使用，避免 Magpie 云同步把 127.0.0.1 推送到其他设备
magpie.com provider this-device $ProviderId yes

Write-Host ">>> 配置完成，正在测试连通性（请确保 llama-swap 已启动）..." -ForegroundColor Green
magpie.com provider test $ProviderId
