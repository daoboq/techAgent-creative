# techAgent

techAgent 是一个面向 K12 教学的本地 RAG 知识工作台，覆盖教材解析、知识库构建、流式问答、引用追溯和回答质量评估。

项目的 PDF 结构化解析能力建立在开源项目 **[MinerU](https://github.com/opendatalab/MinerU)** 之上。MinerU 负责从复杂教材 PDF 中提取页面布局、标题、段落、表格、公式和图片，techAgent 再将结构化结果转成可检索的知识切片并接入 LangGraph 问答流程。

> 当前应用版本：`1.0.0`

## 界面预览

### 智能问答

![智能问答工作台](docs/assets/screenshots/intelligent-qa.png)

### 文档管理

![文档管理工作台](docs/assets/screenshots/document-management.png)

## 为什么使用 MinerU

教材和教辅 PDF 往往包含多栏排版、图表、公式和跨页内容，只做普通文本抽取容易丢失语义层级。techAgent 使用开源 MinerU 作为文档解析层，重点解决以下问题：

- 保留标题层级和阅读顺序，为章节、小节和知识点划分提供依据。
- 保留页码、表格、公式和图片信息，避免清洗阶段破坏关键内容。
- 支持复杂 PDF 的 OCR 和版面解析，可作为 PDF 自动入库入口。
- 既可自动调用 MinerU，也可直接导入 MinerU 生成的结构化 JSON 或 Markdown。
- MinerU 在独立 Python 环境中运行，不进入 techAgent 的主依赖环境，便于分别升级和维护。

MinerU 的安装方式、模型下载和许可证说明请以其官方仓库为准。

## 主要能力

| 模块 | 能力 |
| --- | --- |
| MinerU 文档解析 | PDF 自动转换、MinerU JSON 导入、标题与页码保留、表格和公式结构处理 |
| 文档入库 | PDF、Markdown、TXT、MinerU JSON 上传、清洗、切片、向量化、状态查询和删除 |
| 混合检索 | Milvus 稠密检索、BM25 稀疏检索、RRF 融合和 Candidate Top-K 控制 |
| 质量门控 | CrossEncoder 重排、相关性阈值、检索质量判断和低置信度拒答 |
| 复杂问题 | 多查询改写、问题拆解、子问题检索、独立重排、子答案生成和最终合成 |
| 智能问答 | REST 问答、SSE 流式回答、会话隔离、知识出处和用户反馈 |
| 数据导入 | 从关系型数据库按批读取数据并进入知识库流水线 |
| 质量评估 | RAGAS 答案质量评估、自动问答样本评估、检索评估和门控阈值校准 |
| Web 工作台 | 问答、文档管理、效果评估三个响应式页面 |
| 本地 CLI | 环境初始化、服务启停、样例上传、问答、日志和评估命令 |

## 使用 MinerU 解析教材

### 1. 安装开源 MinerU

请在独立环境中按照 [MinerU 官方文档](https://github.com/opendatalab/MinerU) 安装 MinerU 4.x。techAgent 默认通过 `mineru-kit` 命令调用 MinerU。

确认 MinerU 可用后，在 `.env.local` 中配置：

```env
MINERU_CLI=<mineru-kit 可执行文件路径>
MINERU_HOME=./data/mineru_home
MINERU_TIER=standard
MINERU_OCR_MODE=auto
MINERU_TIMEOUT_SECONDS=1800
MINERU_OUTPUT_DIR=./data/mineru_outputs
```

配置说明：

| 变量 | 作用 |
| --- | --- |
| `MINERU_CLI` | MinerU CLI 可执行文件路径 |
| `MINERU_HOME` | MinerU 模型、缓存和运行文件目录 |
| `MINERU_TIER` | MinerU 解析档位，默认 `standard` |
| `MINERU_OCR_MODE` | OCR 模式，默认 `auto` |
| `MINERU_TIMEOUT_SECONDS` | 单次转换超时，默认 1800 秒 |
| `MINERU_OUTPUT_DIR` | ZIP、Markdown、Middle JSON 和图片等输出目录 |

### 2. 上传 PDF 并自动调用 MinerU

在 Web 工作台的“文档管理”页上传 PDF，并将切片策略选择为 `mineru`。

techAgent 将依次完成：

1. 保存上传的 PDF 并创建文档记录。
2. 在独立环境运行 MinerU，解析版面、标题、表格、公式和图片。
3. 从 MinerU 输出中提取 `middle_json.json` 和 Markdown。
4. 按标题层级、页码和 block 类型生成结构化知识切片。
5. 清洗文本并写入 Milvus 向量库。
6. 更新文档状态、切片数量和转换结果。

也可以直接调用上传接口：

```bash
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
  -F "file=@sample_docs/教材_物理_浮力.pdf" \
  -F "subject=物理" \
  -F "grade=八年级" \
  -F "chapter=第十章 浮力" \
  -F "strategy=mineru"
```

### 3. 直接导入 MinerU 结构化结果

如果已经在外部完成 MinerU 解析，可以跳过自动转换，直接上传 `content_list.json` 或保留标题的 MinerU Markdown：

```bash
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
  -F "file=@content_list.json" \
  -F "subject=数学" \
  -F "grade=五年级" \
  -F "strategy=mineru"
```

JSON 文件必须使用 `strategy=mineru`。MinerU 结构化切片会保留 `text_level`、`page_idx`、标题路径、表格、公式和图片 block。

上传时 `grade` 为必填项，可选范围是“一年级”至“十二年级”。问答中选择具体年级时，只检索该年级资料；显式选择“全部”时才会跨年级检索。

### 4. 转换产物

MinerU 自动转换结果保存在 `MINERU_OUTPUT_DIR/<doc_id>/`，包括：

- 原始 ZIP 文件。
- `middle_json.json`。
- Markdown 文件。
- 页面图片和其他解析资源。

这些文件可用于审计解析结果、重新切片或排查检索问题。运行产物默认不提交到 Git。

## 其他切片策略

| 策略 | 说明 |
| --- | --- |
| `mineru` | MinerU 自动转换或 MinerU 结构化结果导入，推荐用于教材 PDF |
| `textbook` | 根据 PDF 目录、章节和标题结构切片 |
| `recursive` | 按字符递归切分，适合普通长文本 |
| `markdown` | 按 Markdown 标题层级切片 |
| `semantic` | 根据语义边界生成切片 |

## 快速开始

### 环境要求

- Python `3.11` 至 `3.13`
- Docker Desktop，用于运行 MySQL 8.0 与 Milvus Standalone
- 已安装的 [MinerU](https://github.com/opendatalab/MinerU)，仅自动解析 PDF 时需要
- 可访问 OpenAI 兼容 LLM 接口，默认示例使用 DeepSeek
- 国内网络建议配置 Hugging Face 镜像

### 启动数据库容器（MySQL + Milvus）

项目通过 Docker Compose 统一运行 MySQL 8.0 和 Milvus Standalone（包含 etcd、MinIO），在项目根目录执行：

```powershell
docker compose --env-file .env.local up -d
docker compose --env-file .env.local ps
```

MySQL 就绪后监听 `127.0.0.1:3306`，数据持久化到 `./volumes/mysql`。首次启动后初始化业务表：

```powershell
python scripts/init_mysql.py --skip-create
```

Milvus 就绪后监听 `http://127.0.0.1:19530`，健康检查端点位于 `http://127.0.0.1:9091/healthz`。如果使用已有的 MySQL 或 Milvus 服务，可以跳过对应容器，只需在 `.env.local` 中把 `MYSQL_*` 或 `K12_MILVUS_URI` 指向已有服务地址。

可选的 Attu 可视化界面：

```powershell
docker run -d --name milvus-attu --network milvus -p 8080:3000 -e MILVUS_URL=milvus-standalone:19530 zilliz/attu:v2.5.12
```

浏览器访问 <http://localhost:8080>。

### 使用 CLI 初始化

```bash
git clone https://github.com/daoboq/techAgent-creative.git
cd techAgent-creative

./techAgent setup
./techAgent db-init
./techAgent start
```

`./techAgent` 是 POSIX Shell 入口。Windows 环境可以使用 Git Bash、WSL，或直接运行：

```powershell
python scripts/techAgent.py setup
python scripts/techAgent.py db-init
python scripts/techAgent.py start
```

启动后访问：

- Web 工作台：<http://localhost:8000/>
- OpenAPI 文档：<http://localhost:8000/docs>
- 健康检查：<http://localhost:8000/health>

### 手动安装

Linux 或 macOS：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env.local
python scripts/init_mysql.py
python main.py
```

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env.local
python scripts/init_mysql.py
python main.py
```

首次启动会下载 Embedding 和 Reranker 模型。国内网络可在 `.env.local` 中配置：

```env
HF_ENDPOINT=https://hf-mirror.com
```

### LLM 配置

```env
LLM_API_KEY=<你的 API Key>
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

`LLM_BASE_URL` 和 `LLM_MODEL` 可替换为其他 OpenAI 兼容服务。

### MySQL 配置

业务数据默认存储在 Docker Compose 启动的 MySQL 8.0 中。首次启动前，在 `.env.local` 中填写：

```env
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=techagent
MYSQL_PASSWORD=<你的数据库密码>
MYSQL_ROOT_PASSWORD=<root 密码>
MYSQL_DATABASE=techAgent_creative
MYSQL_CHARSET=utf8mb4
```

Compose 首次创建 `./volumes/mysql` 时，会根据上述 `MYSQL_DATABASE`、`MYSQL_USER` 和 `MYSQL_PASSWORD` 自动创建业务库与应用账号。数据库就绪后初始化业务表：

```powershell
python scripts/init_mysql.py --skip-create
```

如果继续使用已有的本地 MySQL，可参考 `.env.example` 在 `.env.local` 中配置本地连接信息，再执行 `python scripts/init_mysql.py`。容器默认创建的是空库，原有本地数据需要先通过 `mysqldump` 导出，再导入 `techagent-mysql`。

初始化脚本会创建或确认以下表：

- `documents`
- `qa_records`
- `auto_eval_samples`
- `evaluation_records`

也可以通过完整 SQLAlchemy URL 覆盖分项配置：

```env
DATABASE_URL=mysql+aiomysql://techagent:password@127.0.0.1:3306/techagent?charset=utf8mb4
```

如果密码包含 `@`、`:`、`/` 等字符，建议使用 `MYSQL_*` 分项配置，程序会自动进行 URL 编码。

SQLite 仅保留为自动化测试使用临时数据库的能力，不再是默认业务存储。

## 常见使用流程

### 上传样例并问答

```bash
./techAgent upload-samples --grade 七年级
./techAgent list-docs
./techAgent ask "一元一次方程怎么解？" --subject 数学 --grade 七年级
```

`upload-samples` 的 `--grade` 为必填参数；命令行上传与 Web 上传使用相同的年级约束。

### 查看服务状态

```bash
./techAgent status
./techAgent health
./techAgent logs --lines 120
```

### 停止服务并清理样例

```bash
./techAgent delete-samples
./techAgent stop
```

### 更多 CLI 命令

| 命令 | 用途 |
| --- | --- |
| `./techAgent help` | 查看完整命令列表 |
| `./techAgent setup` | 创建 `.env.local`、虚拟环境并安装依赖 |
| `./techAgent db-init` | 创建 MySQL 数据库并初始化业务表 |
| `./techAgent start` | 后台启动服务 |
| `./techAgent start --reload` | 开发模式启动，Python 文件变化后自动重启 |
| `./techAgent stop` | 停止服务 |
| `./techAgent restart` | 重启服务 |
| `./techAgent status` | 查看 PID 和日志位置 |
| `./techAgent health` | 调用健康检查 |
| `./techAgent logs -f` | 持续查看日志 |
| `./techAgent open` | 打开 Web 工作台 |
| `./techAgent open --docs` | 打开 OpenAPI 文档 |

设置 `APP_RELOAD=true` 可开启 Uvicorn 热重载。热重载只监听 Python 文件，HTML、CSS 和 JS 仍通过刷新浏览器更新；开发完成后可设置 `APP_RELOAD=false` 或运行 `./techAgent start --no-reload` 关闭。
| `./techAgent list-docs` | 查看已入库文档 |
| `./techAgent ask "问题"` | 从命令行发起 RAG 问答 |
| `./techAgent as` | 运行自动样本 RAGAS 评估 |
| `./techAgent test` | 运行核心回归测试 |

CLI 运行状态保存在 `.run/`：

- `.run/techAgent.pid`
- `.run/techAgent.log`
- `.run/sample-docs.json`

## 问答与检索

### 问答接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/api/v1/rag/ask` | 非流式问答 |
| `POST` | `/api/v1/rag/ask-stream` | SSE 流式问答 |
| `POST` | `/api/v1/rag/feedback` | 提交回答反馈 |
| `GET` | `/health` | 服务、MySQL、向量库和 LLM 配置状态 |

问答请求示例：

```bash
curl -X POST http://localhost:8000/api/v1/rag/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "浮力产生的原因是什么？",
    "subject": "物理",
    "grade": "八年级",
    "user_id": "demo",
    "session_id": "demo-session"
  }'
```

### 检索流程

1. 判断问题是否为教育类知识问题。
2. 根据问题复杂度选择直接检索、多查询改写或问题拆解。
3. 使用 Milvus 稠密检索和本地 BM25 召回候选文档。
4. 使用 RRF 融合两路排名。
5. 使用 CrossEncoder 进行重排。
6. 根据重排分数和子问题覆盖情况作出接受、重试或拒答决定。
7. 门控通过后生成回答，并返回引用来源、耗时和复杂度。

低置信度问题不会强制生成答案。默认门控模式为 `enforce`，可通过 `RETRIEVAL_GATE_MODE` 调整。

## 文档 API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/api/v1/documents/upload` | 上传文档并进入入库流水线，`grade` 必填 |
| `POST` | `/api/v1/documents/import/sql` | 从 SQL 数据源导入，`grade` 必填 |
| `GET` | `/api/v1/documents/list` | 查询文档列表 |
| `DELETE` | `/api/v1/documents/{doc_id}` | 删除文档及对应向量 |

上传接口支持 `.pdf`、`.md`、`.txt` 和 MinerU `.json`。普通 JSON 文件必须使用 `strategy=mineru`。

## 评估体系

### RAGAS 答案质量评估

```bash
python evaluation/cli.py validate --file data/test_sets/manual_v1.jsonl
python evaluation/cli.py evaluate --from-file evaluation/sample_test.json
python evaluation/cli.py evaluate --from-file data/test_sets/manual_v1.jsonl --live
```

评估历史保存在 `evaluation_records` 表，Web 工作台可查看聚合得分、逐样本结果和配置快照。

基于 MinerU 五年级数学教材生成的测试集位于：

- `data/test_sets/grade5_math_mineru_eval_v1.jsonl`
- `data/test_sets/grade5_math_mineru_ragas_v1.jsonl`

使用前应人工复核标准答案和真实 `chunk_id`。

### 自动问答样本评估

门控通过并成功生成的教育类回答会自动沉淀到 `auto_eval_samples`。闲聊、拒答和异常回答不会被采集。

```bash
./techAgent as
./techAgent as --limit 100
./techAgent as --subject 数学 --grade 七年级 --metrics faithfulness,answer_relevancy
```

### 检索评估

```bash
python evaluation/cli.py retrieval-evaluate \
  --from-file data/test_sets/retrieval_manual_v1.jsonl

python evaluation/cli.py retrieval-calibrate \
  --from-file data/test_sets/retrieval_manual_v1.jsonl \
  --max-false-accept-rate 0.05
```

报告包含 Recall、Precision、MRR、nDCG、错误接受率、错误拒绝率、拒答准确率、重试恢复率和链路延迟。

## 常用配置

| 配置 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` | 空 | OpenAI 兼容接口密钥 |
| `LLM_BASE_URL` | `https://api.deepseek.com` | 模型接口地址 |
| `LLM_MODEL` | `deepseek-chat` | 聊天模型 |
| `MINERU_CLI` | 空 | MinerU CLI 路径 |
| `MINERU_HOME` | `./data/mineru_home` | MinerU 运行目录 |
| `MINERU_TIER` | `standard` | MinerU 解析档位 |
| `MINERU_OCR_MODE` | `auto` | OCR 模式 |
| `MINERU_OUTPUT_DIR` | `./data/mineru_outputs` | MinerU 输出目录 |
| `K12_MILVUS_URI` | `http://127.0.0.1:19530` | Milvus Standalone 服务地址 |
| `K12_MILVUS_TOKEN` | 空 | Milvus 开启鉴权后使用的访问令牌 |
| `MYSQL_HOST` | `127.0.0.1` | MySQL 主机 |
| `MYSQL_PORT` | `3306` | MySQL 端口 |
| `MYSQL_USER` | `techagent` | MySQL 应用账号 |
| `MYSQL_PASSWORD` | 空 | MySQL 密码，必须写入本地 `.env.local` |
| `MYSQL_DATABASE` | `techagent` | 业务数据库名 |
| `MYSQL_CHARSET` | `utf8mb4` | MySQL 字符集 |
| `DB_POOL_SIZE` | `10` | SQLAlchemy 连接池大小 |
| `DB_MAX_OVERFLOW` | `20` | 连接池溢出连接数 |
| `DB_POOL_RECYCLE` | `1800` | 连接回收秒数 |
| `DATABASE_URL` | 自动生成 | 可覆盖完整数据库连接串 |
| `UPLOAD_DIR` | `uploaded_docs/` | 上传文件保存目录 |
| `EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | Embedding 模型 |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | 重排模型 |
| `ENABLE_RERANKER` | `true` | 是否启用 CrossEncoder |
| `RETRIEVAL_GATE_MODE` | `enforce` | `enforce` 强制门控，`observe` 观察模式 |
| `RETRIEVAL_ACCEPT_TOP1_THRESHOLD` | `0.60` | 普通问题接受阈值 |
| `COMPLEX_ACCEPT_TOP1_THRESHOLD` | `0.45` | 复杂问题接受阈值 |
| `MAX_RETRIES` | `2` | 普通问题最大重试次数 |
| `ENABLE_DEEP_COMPLEX_MODE` | `true` | 启用复杂问题深度处理 |

项目使用 `K12_MILVUS_URI`，不要改为通用的 `MILVUS_URI`，避免与 `pymilvus` 读取同名环境变量产生冲突。Milvus 开启鉴权后，在 `.env.local` 中设置 `K12_MILVUS_TOKEN=username:password`。

## 代码结构

```text
techAgent-creative/
├── main.py
├── config.py
├── techAgent
├── scripts/
│   ├── techAgent.py
│   └── init_mysql.py
├── api/
├── core/
│   ├── graph.py
│   ├── vectorestore.py
│   ├── reranker.py
│   ├── retrieval_quality.py
│   ├── nodes/
│   └── strategies/
├── ingestion/
│   ├── mineru.py
│   ├── textbook_chunker.py
│   └── pipeline.py
├── services/
│   ├── mineru_converter.py
│   ├── document_service.py
│   └── rag_service.py
├── evaluation/
├── models/
├── static/
├── sample_docs/
├── data/test_sets/
└── test/
```

## 数据与隐私

- `.env.local`、`.env`、临时 SQLite 文件、Docker 数据目录 `volumes/`、上传文档、MinerU 解析产物和运行日志均已加入 `.gitignore`。
- 正式业务数据存储在 Docker MySQL 的数据目录 `./volumes/mysql`，应使用独立账号、最小权限和定期备份。
- 仓库只提供 `.env.example` 模板；本地开发配置写入被 `.gitignore` 忽略的 `.env.local`，不得提交真实 API Key 或访问令牌。
- `uploaded_docs/` 和 `data/mineru_outputs/` 可能包含教材正文、图片或内部资料，发布前应单独审查。
- 如果需要提交评测集，应先确认其中不包含学生姓名、联系方式或其他个人信息。

## 测试

运行核心测试：

```bash
./techAgent test
```

运行更多后端检查：

```bash
.venv/bin/python test/test_cleaner.py --unit-only
.venv/bin/python test/test_strategies.py --unit-only
.venv/bin/python test/test_complex_question.py
.venv/bin/python test/test_refactor_smoke.py
.venv/bin/python test/test_retrieval_v1.py
.venv/bin/python test/test_graph_v1.py
.venv/bin/python test/test_retrieval_evaluation.py
.venv/bin/python test/test_auto_eval_samples.py
.venv/bin/python test/test_project_cli.py
```

## 常见问题

### MinerU 调用失败

检查以下内容：

1. `MINERU_CLI` 是否指向有效的 `mineru-kit`。
2. MinerU 是否已在独立环境中安装完成。
3. MinerU 所需模型是否已经下载。
4. `MINERU_HOME` 和 `MINERU_OUTPUT_DIR` 是否具有写入权限。
5. `MINERU_TIMEOUT_SECONDS` 是否足够处理当前 PDF。

查看服务日志：

```bash
./techAgent logs --lines 160
```

### PDF 解析结果缺少标题或表格

优先使用 `strategy=mineru`，并检查 MinerU 生成的 `middle_json.json` 和 Markdown。原始解析结构不完整时，后续切片无法恢复丢失的信息。

### `/health` 返回 unhealthy

- 检查 Docker Desktop 是否运行，以及 `docker compose --env-file .env.local ps` 中 `techagent-mysql`、`milvus-etcd`、`milvus-minio`、`milvus-standalone` 是否均为 `healthy`。
- 检查 `.env.local` 中的 `MYSQL_*` 配置和数据库账号权限。
- 检查 `K12_MILVUS_URI` 是否指向 `http://127.0.0.1:19530` 或已有的 Milvus 服务地址。
- 检查 Embedding 模型是否下载成功。
- 检查 `.env.local` 中的 LLM 配置。
- 查看 `.run/techAgent.log` 或 `./techAgent logs`。

### 首次启动很慢

首次运行需要下载 Embedding 和 Reranker 模型；启用 MinerU 后，MinerU 还可能单独下载自己的模型。

### 如何重置本地数据

先停止服务：

```bash
./techAgent stop
```

然后停止并移除数据库容器：

```powershell
docker compose --env-file .env.local down
```

按需备份并清理 `uploaded_docs/`、`volumes/`、`.run/` 和 `data/mineru_outputs/`。MySQL 业务数据位于 `volumes/mysql`，删除该目录会清空业务库：

```powershell
Remove-Item -Recurse -Force .\volumes\mysql
```

删除 MySQL 表或向量库会丢失已入库文档、问答记录和评估历史。

## 项目声明

本项目仅供学习、研究与参考使用，不得用于任何商业用途，亦不得允许他人进行商用。
