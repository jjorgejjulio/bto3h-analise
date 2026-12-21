# ap_skim — cortes loose em dados do AP via condor

Pega os arquivos de uma amostra do Analysis Productions, aplica os cortes loose em jobs do
condor e salva no CERNBox em partes de no máximo 49 GB:

```
<output_dir>/<name>_part1.root, <name>_part2.root, ...
```

Tudo é comandado por um YAML em `configs/` com 4 chaves obrigatórias:

```yaml
ap_path:    /eos/lhcb/grid/prod/lhcb/anaprod/lhcb/LHCb/Collision25/REALDATA.ROOT/00416941   # ou apd:bnoc/cbpf_hhh/<amostra>
cuts_yaml:  cuts/OfflineSel_BToHHH_loose.yaml
name:       butohhh_collision25_sprucing25r1_magdown
output_dir: /eos/user/j/jobarrei/dados_2025/data
```

As opções extras (árvores, tamanho das partes, arquivos por job, flavour...) estão comentadas em
`configs/exemplo.yaml`. Os dados de 2025 já estão configurados em `configs/dados_2025/data/` (2
amostras) e `configs/dados_2025/mc/` (5 amostras). A saída vai para
`/eos/user/j/jobarrei/dados_2025/{data,mc}/`.

## Rodar (no lxplus)

```bash
cd ~/work/ap_skim
./submit.sh configs/dados_2025/*/*.yaml --dry-run   # testa todos, não submete nada
./submit.sh configs/dados_2025/*/*.yaml             # submete todos
./submit.sh configs/<config>.yaml --max-files 4     # teste rápido de um, com 4 arquivos
```

Um config com erro não impede os outros, e no fim aparece um resumo. Um config cujas
`_partN.root` já existem é pulado.

## Árvores

Por padrão, todas as árvores do 1º arquivo recebem o corte, menos lumi e verdade do MC
(`MCDecayTree`), que são copiadas inteiras. O submit mostra o que foi para cada lado (`cortadas`
/ `inteiras`). Dá para fixar isso no config com `trees: [...]` e `copy_trees: [...]`.

Antes de submeter, o `submit.py` já testa o corte em 2000 eventos do 1º arquivo. Se faltar uma
branch, ele para ali e mostra quais nomes não existem. `--dry-run` monta e testa tudo sem
submeter.

## O que acontece

1. `submit.py` acha os arquivos (diretório do EOS, glob, `.txt` ou apd) e divide em jobs de
   `files_per_job` arquivos. Depois cria `jobs/<name>/` com as listas, os `.sub`, o DAG e uma
   cópia do código, do config e dos cortes, e então submete o DAG.
2. Jobs de skim: aplicam o corte em cada arquivo e sobem um chunk por arquivo para
   `<output_dir>/_tmp_<name>/chunks/`.
3. Job de merge (só começa quando todos os skims terminaram): agrupa os chunks até 49 GB, faz o
   `hadd` de cada parte, confere se o número de eventos bate, renomeia para `_partN.root`, apaga
   os chunks daquela parte e no fim apaga o `_tmp_<name>`.

## Acompanhar e consertar

```bash
condor_q -dag -nobatch                          # status
tail -f jobs/<name>/<name>.dag.dagman.out       # log do DAG
less jobs/<name>/logs/skim_7.out                # log de um job (eventos in -> out por arquivo)
less jobs/<name>/logs/merge.out                 # partes criadas, eventos e tamanho de cada uma
```

Cada job tenta 3 vezes. Se mesmo assim algum falhar, o DAG para sem fazer o merge. Veja o
`logs/skim_<i>.err`, corrija e submeta de novo **o mesmo DAG**. O condor usa o arquivo de rescue e
roda só o que faltou:

```bash
cd jobs/<name> && condor_submit_dag <name>.dag
```

Para refazer do zero com o mesmo `name`: `./submit.sh configs/<config>.yaml --clean`. Isso apaga
o tmp e a pasta do job, mas nunca as `_partN.root`, que você precisa apagar à mão.

## Observações

- No pico, o EOS guarda os chunks (~ tamanho final) + 1 parte de 49 GB. Veja se a quota do CERNBox aguenta.
- O MC pode ter nomes de branch diferentes dos dados. Se o teste do corte acusar isso, crie outro YAML em `cuts/`.
- Os cortes aceitam o formato `BaseSel:` (lista de strings) e o formato do `study_selections`
  (`var: {cuts: [["< 0.5", true, RUN3]]}`). Nesse formato, só o corte RUN3 de cada variável é usado.
