# Checklist de submissão — Trabalho Prático de IA (2026/1)

Status auditado em 19/06/2026. Cada item concluído contém a evidência correspondente.

## Coleção

- [x] Coleção tem entre 1.000 e 5.000 artigos. — `data/corpus.jsonl`: 1.500 IDs únicos.
- [x] Tema da coleção está alinhado ao seu projeto de pesquisa. — Alfabetização, dislexia, jogos educacionais, AlphaTrack e visão computacional.
- [x] Critérios de coleta (palavras-chave, categorias, janela temporal) estão documentados. — `config/project.json`, README e metodologia do relatório.
- [x] Arquivos `arxiv_raw.jsonl` e `corpus.jsonl` (ou link externo) estão na entrega. — Ambos foram confirmados no ZIP final.

## Pré-processamento

- [x] Decisões de tokenização / *stopwords* / *stemming* estão justificadas no relatório. — Stemming não foi usado e a decisão está documentada.
- [x] Mesmo pré-processamento é aplicado a consultas e documentos. — BM25 usa `tokenize()` em ambos; MiniLM usa a mesma normalização de espaços em ambos.

## Modelos

- [x] **BM25 implementado**, hiperparâmetros documentados, conexão com paradigma probabilístico discutida. — `k1=1,5` e `b=0,75`.
- [x] **KNN/recuperador denso implementado**, escolha da representação justificada. — MiniLM, embeddings normalizados e cosseno.
- [x] Pelo menos 1 (Mestrado) ou 2 (Doutorado) módulos de aprofundamento implementados. — M5, ranking híbrido por RRF.
- [x] **Não aplicável ao nível Mestrado:** Doutorado exige que M1 ou M5 esteja entre os escolhidos. — Ainda assim, M5 foi implementado.

## Avaliação

- [x] 10 a 20 *queries* criadas, refletindo o tema da coleção. — Dez queries em `eval/queries.tsv`.
- [x] Arquivo `qrels.tsv` com anotações manuais de relevância sobre o *top-k* dos modelos (*pooling*). — 163 julgamentos manuais em `eval/qrels.tsv`.
- [x] Métricas P@k, R@k e MAP (ou nDCG) reportadas, com análise. — P@10, R@10, MAP e nDCG@10 no relatório e em `results/`.
- [x] Análise qualitativa de pelo menos 2 *queries* (acertos e falhas). — q3 e q4 na seção de resultados.
- [x] **Não aplicável ao nível Mestrado:** teste estatístico de significância exigido apenas para Doutorado.

## Relatório

- [x] Formato SBC, até 10 páginas. — PDF SBC compilado com cinco páginas.
- [x] Seções: Resumo, Introdução, Trabalhos Relacionados, Metodologia, Avaliação, Resultados, Discussão, Conclusão, Referências. — Resultados e Discussão aparecem em seção conjunta, conforme o enunciado.
- [x] Subseção dedicada à relação entre coleção e tema de pesquisa do aluno. — “Escopo da coleção e relação com o projeto de pesquisa”.
- [x] Conexões explícitas entre componentes implementados e tópicos da disciplina. — BM25/probabilístico, embeddings/KNN e RRF/M5.
- [x] Declaração curta de uso de IA generativa (se houve).
- [x] Link do vídeo em nota de rodapé na conclusão. — URL pública inserida em `relatorio/relatorio.tex`.

## Reprodutibilidade

- [x] `README.md` com instruções claras de como reproduzir.
- [x] `requirements.txt` declarando dependências. — Versões diretas fixadas.
- [x] Notebooks / scripts executam sem ajustes manuais excessivos. — Pipeline baseado em scripts; oito testes automatizados aprovados.
- [x] Sementes aleatórias fixadas onde relevante. — `random_seed=42` em `config/project.json`.

## Vídeo

- [x] Duração ≤ 8 minutos. — O novo MP4 público foi medido em 7min53,5s.
- [x] Cobre motivação, decisões de projeto, modelos, metodologia e resultados. — Conteúdo apresentado no vídeo final validado.
- [x] Hospedado em plataforma de acesso público (YouTube ou Google Drive). — Google Drive verificado anonimamente com resposta HTTP 200 e conteúdo `video/mp4`.
- [x] Link incluído no relatório e em `LINKS.txt`.

## Empacotamento

- [x] `.zip` único contendo: relatório PDF, código-fonte, `eval/`, `README.md`, `requirements.txt`, `LINKS.txt`. — Conteúdo obrigatório confirmado e sem campos pendentes.
- [ ] Submetido no AVA até **23:59 de 19/06/2026**, conforme o enunciado oficial.
