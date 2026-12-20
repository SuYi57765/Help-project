# 第一章　电商客服纯对话

从 `Demo_real` 目录运行。服务提供中文流式客服、单会话多轮记忆和独立售后描述提取。订单号仅来自输入文本，服务没有查询或退款权限。

## 启动

需要 Python 3.11、uv 和可访问的 OpenAI 兼容 Chat Completions 端点。在 PowerShell 中执行：

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

首次配置时在本地 `.env` 填入 `OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY`，保存为 UTF-8。已有配置支持 `.env` 内的 `CHAT_BASE_URL`、`CHAT_MODEL`、`CHAT_API_KEY`。按上游支持能力设置 `STRUCTURED_METHOD=json_mode` 或 `json_schema`。输出上限、上下文预算与估算余量见 [.env.example](.env.example)。

```powershell
uv run --locked uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

保持这个窗口运行。浏览器打开 [客服聊天页](http://127.0.0.1:8000/)，输入问题，按 Enter 发送，Shift + Enter 换行。每条客服回复随 SSE 片段逐字显示。继续追问会沿用当前会话，“新对话”会分配独立会话。页面只在当前标签页内保存会话列表，刷新页面将重新开始。后端历史保存在单进程内存中，服务重启即清空。

## 在第二个 PowerShell 窗口演示

以下命令适用于 Windows PowerShell 5.1 和 PowerShell 7。函数把请求体写入临时 UTF-8 无 BOM 文件，避免命令行引号转义和系统默认编码影响中文。每次重跑整段都会创建新的会话标识。

```powershell
chcp 65001 | Out-Null
$utf8 = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = $utf8
$base = 'http://127.0.0.1:8000'
$sid = [guid]::NewGuid().ToString()

function Invoke-DemoPost($path, $body) {
    $file = [System.IO.Path]::GetTempFileName()
    try {
        $json = ConvertTo-Json -InputObject $body -Compress
        [System.IO.File]::WriteAllText($file, $json, $utf8)
        curl.exe --noproxy '*' -f -sS -N -H 'Content-Type: application/json; charset=utf-8' --data-binary "@$file" "$base$path"
        if ($LASTEXITCODE -ne 0) { throw "curl.exe exit $LASTEXITCODE" }
    } finally {
        [System.IO.File]::Delete($file)
    }
}

Invoke-DemoPost '/chat/stream' @{ session_id = $sid; message = '我的订单号是 A123。请确认收到。' }
Invoke-DemoPost '/chat/stream' @{ session_id = $sid; message = '刚才我说的订单号是什么？' }
Invoke-DemoPost '/after-sales/extract' @{ description = '订单 00123 的杯子碎了，请给我换一个杯子。' }
```

观察第一轮逐段出现的 `event: delta` 及其 `data: {"text":"…"}`。上游每给出一个非空正文片段，服务就转发一次。成功以 `event: done` 结束，中途失败会收到 `event: error`。第二轮按收到的顺序拼起 `text`，应能读到 A123。售后结果应含字符串 `"00123"`、类型 `"换货"` 和用户希望换一个杯子的方案。

## 测试与标注评估

```powershell
uv run --locked pytest -q
uv run --locked python -m evals.run
```

pytest 使用可控上游。真实评估无需提前启动 Uvicorn，评估器在进程内调用两个 FastAPI 路由，由应用使用当前配置访问真实上游，产生六次模型请求。五条提取样例逐字段检查，方案须匹配预先列出的同义表达。最后一条显示合成问题、模型回复与判据，请根据当次回复审读并输入 `y` 或 `n`。出现失败或缺少人工判读时进程以非零状态退出。标注和执行顺序固定。模型生成可能随调用变化。

本次测试通过 63 项。评估器遇到损坏的响应 JSON 时，将该样例记为失败并继续，最后打印总分。真实 DeepSeek 配置为 `deepseek-v4-flash`、`json_mode`，首次标注评估通过 6/6。GPT、Claude 和 Ollama 均未实测。详细验收记录见[开发日志](dev-notes/ch01.md)。
