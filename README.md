# Recuperação de Artigos Científicos — Trabalho Final de IA

Sistema de recuperação de artigos sobre alfabetização, dislexia, jogos educacionais,
tecnologias assistivas e visão computacional.

O projeto compara três sistemas:

- **BM25:** recuperação lexical sobre título e *abstract*;
- **Denso:** `all-MiniLM-L6-v2`, embeddings normalizados de 384 dimensões e cosseno;
- **Híbrido M5:** combinação dos rankings BM25 e denso por Reciprocal Rank Fusion (RRF).

**Autor:** Moisés Francisco Ximenes de Souza — RGA 2026.01828  
**Nível:** Mestrado — Universidade Federal de Mato Grosso do Sul

## Requisitos

- Python 3.11 ou 3.12;
- aproximadamente 6 GB livres para instalar todas as dependências;
- internet somente para instalar dependências e baixar o modelo MiniLM quando o índice
  denso for reconstruído.

Os testes unitários e a avaliação dos *runs* já incluídos não acessam a internet.

## Instalação

Clone o repositório ou extraia o ZIP da entrega. Depois, abra o PowerShell na pasta que
contém este `README.md` e execute:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Não é necessário ativar o ambiente virtual. Os exemplos usam diretamente o Python da
`.venv`, evitando problemas com a política de execução do PowerShell.

No Linux ou macOS, substitua `.\.venv\Scripts\python.exe` por `.venv/bin/python`.

## Verificação rápida

### 1. Executar os testes automatizados

Na raiz do projeto:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

O resultado esperado é:

```text
Ran 8 tests
OK
```

Os testes verificam:

- tokenização, normalização e remoção de *stopwords*;
- normalização usada pelo recuperador denso;
- ordenação dos maiores escores;
- comportamento do RRF;
- leitura e escrita do formato TREC;
- rejeição de consultas e documentos duplicados;
- P@k, R@k, AP e nDCG.

### 2. Recalcular as métricas dos rankings entregues

Este comando usa apenas `eval/qrels.tsv` e os três arquivos existentes em `runs/`:

```powershell
.\.venv\Scripts\python.exe eval/evaluate.py `
  --qrels eval/qrels.tsv `
  --runs runs/bm25.trec runs/dense.trec runs/hybrid_rrf.trec `
  --k 10
```

Valores médios esperados:

| Sistema | P@10 | R@10 | MAP | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 0,6900 | 0,5879 | 0,6133 | 0,6148 |
| Denso | 0,7600 | 0,6448 | 0,7003 | 0,7371 |
| Híbrido RRF | 0,7500 | 0,6401 | 0,7427 | 0,7275 |

O comando sobrescreve de forma determinística:

- `results/metrics_by_query.csv`;
- `results/metrics_summary.csv`;
- `results/metrics_table.tex`;
- `results/qualitative_candidates.txt`.

## Diferenças entre o GitHub e o ZIP da entrega

O repositório GitHub contém código, corpus final, consultas, julgamentos, *runs*, resultados
e relatório. Para manter o repositório leve, estes arquivos são excluídos pelo `.gitignore`:

- `artifacts/dense_embeddings.npy`;
- `artifacts/index_manifest.json`;
- `data/arxiv_raw.jsonl`;
- `output/trabalho_final_ia.zip`.

O ZIP submetido no AVA contém também os embeddings, o manifesto do índice e a coleta bruta.
Por isso:

- em um clone do GitHub, os testes e o recálculo das métricas funcionam imediatamente após
  a instalação das dependências;
- para executar a busca densa ou regenerar os *runs* a partir do GitHub, reconstrua primeiro
  o índice com `python -m src.build_indices --force`;
- o script `scripts/package_submission.ps1` deve ser usado no diretório completo da entrega,
  que contém a coleta bruta e os artefatos densos.

## Reprodução completa dos experimentos

O corpus final, as consultas, os julgamentos e os *runs* estão presentes tanto no GitHub
quanto no ZIP. Para reconstruir o índice denso e gerar novamente todos os rankings, execute:

```powershell
.\.venv\Scripts\python.exe -m src.build_indices --force
.\.venv\Scripts\python.exe -m src.generate_runs
.\.venv\Scripts\python.exe eval/evaluate.py `
  --qrels eval/qrels.tsv `
  --runs runs/bm25.trec runs/dense.trec runs/hybrid_rrf.trec `
  --k 10
```

O primeiro comando baixa `sentence-transformers/all-MiniLM-L6-v2` e recria:

- `artifacts/dense_embeddings.npy`, com formato `1500 x 384`;
- `artifacts/index_manifest.json`.

O segundo comando processa as dez consultas de `eval/queries.tsv` e recria:

- `runs/bm25.trec`;
- `runs/dense.trec`;
- `runs/hybrid_rrf.trec`.

Os rankings possuem até 100 documentos por consulta. A semente e os parâmetros estão em
`config/project.json`.

## Executar uma consulta

Depois que o modelo MiniLM estiver disponível localmente — por exemplo, após a reconstrução
do índice — execute:

```powershell
.\.venv\Scripts\python.exe -m src.search `
  --query "educational games for phonological awareness" `
  --system hybrid `
  --top-k 10
```

Valores aceitos por `--system`: `bm25`, `dense` e `hybrid`.

Cada resultado apresenta posição, escore, título, identificador, data e URL do artigo.

## Validar os julgamentos de relevância

Os 163 julgamentos manuais já estão presentes. Para validar `eval/pool.tsv` e reconstruir
`eval/qrels.tsv`:

```powershell
.\.venv\Scripts\python.exe -m src.export_qrels
```

O comando rejeita valores diferentes de 0, 1 ou 2, células vazias, pares duplicados e
consultas sem documentos relevantes.

## Reconstruir o pool de avaliação

Para unir os dez primeiros resultados dos três sistemas:

```powershell
.\.venv\Scripts\python.exe -m src.build_pool --depth 10
```

Esse comando recria `eval/pool.tsv`. Não o execute antes de preservar os julgamentos atuais
caso pretenda alterá-los manualmente.

## Coleta do corpus — opcional

O corpus final de 1.500 artigos já está incluído. Para repetir a coleta pela API do ArXiv:

```powershell
.\.venv\Scripts\python.exe -m src.collect --config config/project.json
```

A coleta salva progresso em `data/collection_state.json` e pode ser retomada executando o
mesmo comando. Como a base ArXiv muda com o tempo, uma nova coleta pode produzir documentos
diferentes dos utilizados no experimento entregue.

Para normalizar novamente apenas os dados já presentes em `data/arxiv_raw.jsonl`:

```powershell
.\.venv\Scripts\python.exe -m src.collect --normalize-only
```

## Estrutura dos arquivos

```text
.
├── artifacts/              # gerado localmente; também incluído no ZIP
├── config/project.json     # corpus, modelos, parâmetros e semente
├── data/                   # corpus e manifesto; coleta bruta somente no ZIP
├── eval/                   # consultas, pool, qrels e avaliador
├── relatorio/              # fonte LaTeX e PDF do artigo
├── results/                # métricas e candidatos para análise qualitativa
├── runs/                   # rankings no formato TREC
├── scripts/                # empacotamento e validação da entrega
├── src/                    # implementação do pipeline
├── tests/                  # testes unitários
├── CHECKLIST.md
├── LINKS.txt
├── README.md
└── requirements.txt
```

No ZIP da entrega existe ainda uma cópia de conveniência do relatório chamada
`relatorio.pdf` na raiz. No GitHub, o PDF está em `relatorio/relatorio.pdf`.

## Parâmetros do experimento

- corpus: 1.500 artigos do ArXiv;
- texto indexado: título + *abstract*;
- BM25: `k1=1.5` e `b=0.75`;
- modelo denso: `sentence-transformers/all-MiniLM-L6-v2`;
- embeddings: 384 dimensões, normalizados;
- profundidade dos *runs*: 100;
- RRF: constante 60;
- avaliação: dez consultas, *pool* top-10 e relevância 0/1/2;
- métricas: P@10, R@10, MAP e nDCG@10.

## Problemas comuns

### `python` não foi encontrado

Instale Python 3.11 ou 3.12 e marque a opção para adicioná-lo ao `PATH`.

### O modelo MiniLM não foi encontrado durante a busca

Execute `python -m src.build_indices --force` usando o Python da `.venv`. Essa etapa requer
internet na primeira execução.

### Os índices pertencem a outro corpus

Execute novamente:

```powershell
.\.venv\Scripts\python.exe -m src.build_indices --force
```

### Somente os testes e as métricas precisam ser conferidos

Não reconstrua o índice. Execute apenas as duas etapas da seção **Verificação rápida**.
