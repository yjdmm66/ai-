# 四卡约束生成 API

本地演示页为 `http://127.0.0.1:18094/`，通过 SSH 将本机 18094 转发到服务器 `127.0.0.1:18094`。

```powershell
ssh -N -L 18094:127.0.0.1:18094 yuejd@59.46.77.53
```

使用原演示 API 的 Bearer 密钥。支持 `GET /healthz`、`GET /v1/examples` 和 `POST /v1/images/generations`。生成方法返回 `data[0].b64_json` 和 `meta`，分辨率为 1024×1024。

| 请求字段 | 作用 |
|---|---|
| `prompt` | 场景或主体描述，必填。招牌例请在 `text_lines` 单独填写文案 |
| `seed` | 可选，默认 42 |
| `mode` | 默认 `auto`。设为 `model` 可直接使用原提示词推理 |
| `text_lines` | 2–6 行指定文字，生成留白后定位、排字和检查边界 |
| `objects` | 每组含 `name`、`count`，可选 `positions`。总数不超过 9。方位可用左上、左中、左下、右上、右中、右下、中上、正中、中下 |
| `exclude`、`desired_appearance` | 前者列出要排除的元素，后者描述应呈现的外观。请把禁用词仅放在 `exclude` |

每次请求可选一种约束。计数和排除路径使用内部提示词改写，响应中的 `checks` 将实际点数和禁用元素验收标记为 `unchecked`。贴字路径返回标签四角和越界像素数。定位或边界不合格时，返回 HTTP 422、原因码和空的 `data`。

自动模式会从常见中文数量和方位句式中提取约束，例如「圆盘内左边两只梨，右边三个苹果」或「木桌上左边放蓝杯，右边放白瓶」。保留用户场景、物体颜色和风格描述，再加入约束提示交给 DMD2 整图生成。响应中的 `checks.recognized_constraints` 列出识别结果。生成图片中的实际数量和位置仍需核对。

PowerShell 调用示例。先在本地会话设置 `QWEN_DEMO_API_KEY` 为已有的演示密钥。

```powershell
$body = @{
  prompt = '奶油色方形告示牌，花店入口'
  seed = 2053
  text_lines = @('春枝花房', '手绑花束 68 元', '周二暂停营业')
} | ConvertTo-Json
$result = Invoke-RestMethod -Uri 'http://127.0.0.1:18094/v1/images/generations' `
  -Method Post -Headers @{ Authorization = "Bearer $env:QWEN_DEMO_API_KEY" } `
  -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
[IO.File]::WriteAllBytes((Join-Path $PWD 'sign.png'), [Convert]::FromBase64String($result.data[0].b64_json))
$result.meta
```

计数请求示例

```json
{"prompt":"俯拍桌面的白色长方盘","seed":2053,"objects":[{"name":"黄色梨","count":2,"positions":["左上","左下"]},{"name":"红苹果","count":3,"positions":["右上","右中","右下"]}]}
```

排除请求示例

```json
{"prompt":"白瓷盘上的巧克力慕斯蛋糕","seed":2053,"exclude":["草莓","水果","奶油装饰"],"desired_appearance":"顶部覆盖平整连贯的纯深棕巧克力釉面"}
```
