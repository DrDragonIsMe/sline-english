# 主谓宾定状补划线工具

一个轻量级单用户 Web 应用，可输入英文或中文短文、上传图片或粘贴 URL，自动按「主谓宾定状补」六种成分进行符号标识。

## 技术方案

- 后端：Python + Flask
- 句法分析：Kimi API（OpenAI 兼容接口）
- URL 正文抓取：trafilatura
- 前端：单页 HTML + 原生 JS + CSS

## 符号约定

| 成分 | 符号 | 示例 |
|------|------|------|
| 主语 | 双横线 `══` | `══他══` 来了 |
| 谓语 | 单横线 `—` | 他 `—来—` 了 |
| 宾语 | 波浪线 `﹏﹏` | 读 `﹏书﹏` |
| 定语 | 小括号 `( )` | `（我的）` 书 |
| 状语 | 中括号 `[ ]` | `［明天］` 走 |
| 补语 | 尖括号 `< >` | 跑得 `＜快＞` |

## 安装

```bash
pip install -r requirements.txt
```

## 配置

设置 Kimi API Key 环境变量：

```bash
export KIMI_API_KEY="sk-..."
```

可选：指定模型（默认 `kimi-for-coding`）：

```bash
export KIMI_MODEL="kimi-for-coding"
```

## 运行

使用启动脚本：

```bash
./start.sh
```

首次使用需要点击页面右上角「设置」配置 API Key、Base URL 和模型名。

停止服务：

```bash
./stop.sh
```

默认监听 `0.0.0.0:8080`，打开浏览器访问：http://127.0.0.1:8080

如需使用其他端口：

```bash
PORT=5001 ./start.sh
```

## 使用方式

1. **输入文本**：直接在文本框中输入英文或中文短文，点击「开始划线」。
2. **上传图片**：拖拽或点击上传包含文字的图片，系统会先 OCR 再分析。
3. **抓取 URL**：粘贴网页链接，点击「抓取正文」，可编辑后再分析。

## 项目结构

```
sline-english/
├── app.py              # Flask 主程序
├── ai_client.py        # Kimi API 调用封装
├── url_fetch.py        # URL 正文抓取
├── requirements.txt    # Python 依赖
├── README.md           # 说明文档
├── static/
│   └── style.css       # 页面样式
└── templates/
    └── index.html      # 前端页面
```
