# Validação das estratégias de geração de sementes (MT4SL)

Ambiente para o **teste de viabilidade** previsto na proposta. Ele compara duas formas de gerar articuladores inéditos a partir de vídeos de treino do ASL Citizen:

| Estratégia | Como gera | Muda a aparência | Muda a cinemática |
|---|---|---|---|
| **SynLibras com pose perturbada** | pontos do MediaPipe perturbados (proporções, espaço de sinalização, ritmo) e redesenhados pelo SynLibras com a aparência de uma foto | sim (foto de referência) | sim (pontos perturbados) |
| **SMPL-X com Blender** | ajuste 3D com o DexAvatar, novos betas (forma do corpo) e ritmo, renderização no Blender | sim (pele, roupa, fundo, textura) | sim (proporções do corpo) |
| **Pontos perturbados** (só modelos de pose) | os mesmos pontos perturbados do SynLibras vão direto ao ST-GCN (`--pontos`), sem vídeo, porque o modelo descarta a aparência | não | sim |

A perturbação de pontos muda proporções, amplitude do movimento dos braços (giro em torno da direção média, ossos com o mesmo comprimento) e ritmo. Escala e deslocamento na imagem também entram, mas somem na normalização pelos ombros do ST-GCN. Tudo funciona com sinais isolados e com frases: o ritmo repete um ciclo a cada ~4 s, e, nas frases, a glosa do manifesto é a sequência de glosas (o C3 exige a frase inteira).

As duas passam pelo mesmo **filtro de validade**:
- **C1, novidade:** a distância ao vídeo de treino mais próximo é medida no espaço que o modelo consome (pontos centrados e escalados pelos ombros, como o ST-GCN normaliza; embeddings do V-JEPA 2 para o I3D). Ela precisa ser pelo menos tão grande quanto a dos sinalizadores retidos do ASL Citizen, que são o padrão-ouro.
- **C2, preservação:** a distância DTW entre a semente gerada e a original, sobre o movimento relativo ao corpo e a forma das mãos, não pode passar da variação natural entre sinalizadores diferentes fazendo o mesmo sinal no treino.
- **C3, reconhecimento:** o top-1 do modelo sob teste é a glosa correta.

Cada semente gera também um **controle** (sem perturbação), que mede quanto da queda vem do próprio gerador.

## Estrutura

```
mt4sl_validacao/
├── validacao_sementes.ipynb   # notebook (Colab conectado ao WSL)
├── config.yaml                # caminhos e parâmetros (ajuste antes de rodar)
├── sut_wrapper.py             # I3D e ST-GCN oficiais do ASL Citizen (modelos sob teste)
├── setup/                     # instalação no WSL (rode na ordem)
│   ├── wslconfig.exemplo
│   ├── 01_base_wsl.sh   02_env_mt4sl.sh   03_synlibras.sh   04_dexavatar.sh   05_blender.sh
│   └── iniciar_jupyter_colab.sh
└── mt4sl_val/                 # código (amostra, pontos, perturbação, geradores, filtro, relatório)
```

## Passo a passo

**1. Memória do WSL.** Por padrão, o WSL usa metade da RAM (12 GB numa máquina de 24 GB). Copie `setup/wslconfig.exemplo` para `C:\Users\<você>\.wslconfig` e rode `wsl --shutdown` no PowerShell. O driver NVIDIA fica só no Windows; não instale driver dentro do WSL.

**2. Clone este repositório em `~/mt4sl-seed-validation` no WSL** (`git clone https://github.com/Edson1337/mt4sl-seed-validation.git ~/mt4sl-seed-validation`).

**3. Instale, na ordem:**
```bash
cd ~/mt4sl-seed-validation/setup
bash 01_base_wsl.sh      # rode duas vezes: a primeira instala o Miniforge e pede para reabrir o terminal
bash 02_env_mt4sl.sh     # ambiente do notebook
bash 03_synlibras.sh     # SynLibras e checkpoint (~860 MB)
bash 04_dexavatar.sh     # DexAvatar, SMPLer-X, Sapiens e HaMeR (demora; compila extensões CUDA)
bash 05_blender.sh       # Blender 4.2 LTS sem interface
```

**4. Arquivos licenciados** (com a SUA conta; não versione nem compartilhe):
- **SMPL-X** (https://smpl-x.is.tue.mpg.de): `SMPLX_NEUTRAL.npz` em `~/ferramentas/DexAvatar/SMPLer-X/common/utils/human_model_files/smplx/`.
- **MANO** (https://mano.is.tue.mpg.de): `MANO_RIGHT.pkl` em `~/ferramentas/DexAvatar/hamer/_DATA/data/mano/`. É exigido pelo HaMeR.
- Para rodar em vídeos próprios, a conta do SGNify não é necessária. Este ambiente gera sozinho o trecho ativo e a classe de uma ou duas mãos de cada sinal.

**5. Dados.**
- **ASL Citizen:** em `pastas.asl_citizen`, com os vídeos em `videos/` e as partições em `splits/`. Se as colunas dos CSVs tiverem outro nome, ajuste `asl_citizen.colunas`.
- **Fotos de aparência para o SynLibras:** meio corpo, de frente, uma por identidade, em `pastas.aparencias`. Elas devem ser de pessoas que **não** estão no ASL Citizen e que consentiram com o uso. Nunca use quadros dos sinalizadores de teste: isso contaminaria o padrão-ouro.
- **Fundos (opcional):** em `pastas.fundos`, para o SMPL-X.

**6. Modelos sob teste.** `bash setup/06_suts.sh` clona o código oficial do ASL Citizen (`microsoft/ASL-citizen-code`, MIT) e baixa os pesos v1.0 do I3D e do ST-GCN para `~/ferramentas`. O `sut_wrapper.py` roda no ambiente `mt4sl` e reproduz o pré-processamento de teste dos autores, com duas diferenças: o I3D completa vídeos curtos sempre com o último quadro (no original, primeiro ou último ao acaso), e o ST-GCN usa o MediaPipe 0.10.14 em vez do 0.8.11. Depois do teste, ative cada um em `sut` no `config.yaml`.

**7. Abra o notebook no Colab, rodando no WSL:**
```bash
bash ~/mt4sl-seed-validation/setup/iniciar_jupyter_colab.sh
```
Copie a URL com `?token=`. No Colab, abra `validacao_sementes.ipynb` (*Arquivo > Fazer upload*), clique em *Conectar > Conectar a um ambiente de execução local* e cole a URL. Rode as células na ordem. A primeira (checagem) mostra em vermelho o que falta.

## Colab com GPU da nuvem (opcional)

O mesmo notebook roda numa VM hospedada do Colab, com o perfil `colab`. O `config.colab.yaml` sobrepõe ao `config.yaml` só o que muda: uma GPU, nenhum conda, SynLibras e SMPL-X desligados e a pasta de trabalho no Drive.
- A workstation continua funcionando sem mudança nenhuma.
- As pastas de trabalho são separadas, então dá para rodar um notebook em cada lugar ao mesmo tempo, **em seções diferentes**.
- Os resultados de cada lugar ficam na sua própria pasta de trabalho. Junte os CSVs no fim.

**Dados no Drive (decisão de 12/12/2026).** O ASL Citizen e os resultados moram em `MyDrive/mt4sl/`, numa pasta privada, que não pode ser compartilhada. A workstation só guarda o que está usando no momento.
- A licença da Microsoft Research não fala em nuvem, mas exige "strict confidence" e proíbe repassar os dados pessoais a terceiros. Por isso a pasta não é compartilhada com ninguém, nem com os bolsistas.
- A decisão está registrada em `resultados_locais/decisoes_para_dissertacao.md`.
- Se `colab.asl_citizen_autorizado` voltar a `false`, a etapa de amostra deixa de rodar no Colab.

```
MyDrive/mt4sl/
├── dados/ASL_Citizen.zip        # 43 GB, baixado uma vez
├── dados/ASL_Citizen/           # partições e vídeos da amostra (~100 MB), extraídos do zip pela seção 1
├── trabalho_colab/              # pasta de trabalho do perfil colab
└── trabalho_workstation/        # cópia da pasta de trabalho da workstation (setup/drive.sh enviar)
```

**O zip, uma vez:** numa célula do Colab, com o Drive montado, use o link direto da página de download do ASL Citizen:
`!wget -c -O /content/drive/MyDrive/mt4sl/dados/ASL_Citizen.zip "<link direto>"`.
Depois disso, a seção 1 do notebook extrai do zip só as partições e os vídeos do manifesto.

**Workstation com os dados no Drive:**
- Uma vez: `sudo apt-get install -y rclone` e `rclone config`, criando o remoto `gdrive` do tipo `drive`.
- Antes de rodar: `bash setup/drive.sh baixar` traz as partições e os vídeos da amostra, sem o zip.
- No fim do turno: `bash setup/drive.sh enviar` manda a pasta de trabalho para o Drive.
- A amostra precisa ter sido extraída antes no Colab (seção 1).

**Uma vez:**
1. Crie no GitHub um token só de leitura para este repositório.
2. Guarde o token nos Segredos do Colab (ícone de chave), com o nome `GITHUB_TOKEN`, e libere o acesso do notebook a ele.

**A cada sessão:**
1. Abra o notebook no Colab e escolha uma GPU em *Ambiente de execução > Alterar o tipo*.
   - A100, L4 ou T4 funcionam.
   - A G4 (Blackwell) não funciona com o torch 2.4.1 preso.
2. Rode a primeira célula de código. Ela monta o Drive, clona ou atualiza o repositório e roda o `setup/colab.sh`.
3. Na primeira vez da VM, a célula reinicia o kernel: rode-a de novo e siga.
4. A checagem (seção 0) mostra em vermelho o que falta.
   - O MediaPipe 0.10.14 exige Python ≤ 3.12. Se o Colab estiver em 3.13, escolha uma versão anterior do ambiente de execução.

**Cuidados:**
- **A VM é apagada ao fim da sessão.** Só o Drive persiste, e é lá que fica a pasta de trabalho.
- **No plano Pro, a sessão cai se o navegador fechar,** porque a execução em segundo plano é só do Ultra.
- **Unidades de computação:** confira o saldo com `colab usage` (Colab CLI) ou na página do Colab.
- O **Colab CLI** (`uv tool install google-colab-cli`) roda o mesmo notebook pelo terminal: `colab new -s mt4sl --gpu A100` e depois `colab exec -s mt4sl -f validacao_sementes.ipynb`.

## GPUs e tempo

- **GPUs 0 e 1:** DexAvatar (Sapiens, SMPLer-X, HaMeR e otimização), via `smplx.gpu_ajuste`. A otimização é limitada pela CPU (um núcleo por semente), então `smplx.ajustes_paralelos` sementes rodam juntas; as etapas pesadas rodam uma por GPU de cada vez.
- **GPU 1:** SynLibras, recuperação dos parâmetros, Blender, V-JEPA 2 e os modelos sob teste.
- Comece com **uma semente** em cada estratégia, como o notebook já faz, e veja o tempo real. O artigo do DexAvatar não informa o tempo de execução, e a otimização é a parte cara. A célula seguinte estima o total para `smplx.max_sementes`.
- Se faltar memória na A4000 (16 GB), troque o Sapiens 1B pelo 0.6B ou reduza `smplx.sapiens_lote`.
- Todas as etapas gravam em disco e pulam o que já existe. Pode interromper e retomar.

## Saídas (em `pastas.trabalho`)

- `amostra/manifesto.csv`: vídeos usados e o papel de cada um.
- `limiares/limiares.json`: limiares de C1 e C2 e as distribuições que os definiram.
- `geracao/<estrategia>/<semente>/<identidade>/video.mp4` (ou `pontos.npz`, na estratégia de pontos) e `meta.json`: o vídeo e, no meta, a identidade, o hash e os tempos.
- `avaliacao/resultados.csv`, `resumo.csv`, `sut_originais.csv` e `figuras/`.

## Limpeza ao fim do experimento (máquina compartilhada)

Só a amostra do manifesto é extraída do ASL Citizen (cerca de 100 MB). O zip de 43 GB fica no Drive (`MyDrive/mt4sl/dados/ASL_Citizen.zip`) enquanto o experimento durar, para reextrair vídeos se o bloco `amostra:` do `config.yaml` mudar. Ao terminar:

1. A licença do ASL Citizen exige apagar os dados **e as cópias** ao fim da pesquisa:
   - **no Drive:** `MyDrive/mt4sl/dados/` inteira e os pontos (`.npz`) das pastas `trabalho_*`. Esvazie também a lixeira do Drive, porque os arquivos apagados ficam lá por 30 dias;
   - **no WSL:** `~/dados/ASL_Citizen` (e o zip, se houver um ali) e os vídeos gerados em `pastas.trabalho`.
2. O disco virtual do WSL não diminui sozinho. Feche o WSL e, no **PowerShell como administrador**, rode:
   ```powershell
   wsl --shutdown
   $vhd = (Get-ChildItem -Path "$env:LOCALAPPDATA\Packages" -Recurse -Filter ext4.vhdx -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
   $vhd   # confira se termina em ext4.vhdx
   "select vdisk file=`"$vhd`"`nattach vdisk readonly`ncompact vdisk`ndetach vdisk" | Out-File -Encoding ascii $env:TEMP\compactar.txt
   diskpart /s $env:TEMP\compactar.txt
   ```

## Melhorias adiadas (SynLibras)

Discutidas em 23/11/2026 e seguradas para não mudar os vídeos no meio da amostra. Se entrarem, regenerar todo o SynLibras.

1. **Interpolar lacunas curtas das mãos e suavizar os pontos** (Savitzky–Golay ou One Euro) só na entrada do SynLibras, controle incluído. Hoje, se falta um ponto da mão, `para_openpose` manda a mão zerada e o gerador desenha o braço sem mão; o tremor do MediaPipe vira cintilação, porque cada quadro é gerado isoladamente. A estratégia de pontos continua com os pontos crus (é o que o ST-GCN vê no treino). Não é RM: a RM2 adiciona ruído.
2. **Encaixar o esqueleto no corpo da foto** (ombros, nariz, olhos, tamanho da cabeça medidos pelo MediaPipe na foto), mantendo movimento, amplitude e ritmo da semente perturbada. O SynLibras foi treinado com foto e pose da mesma pessoa; a diferença de corpo vira deformação.
3. **Descartadas:** super-resolução (o I3D reduz para 256×256), interpolação de quadros (seria a RM4), filtro temporal nos quadros (borra as mãos) e retreino com o ASL Citizen (prazo; a aparência lembraria o treino).

Antes de implementar, medir a fração de quadros sem mão no trecho ativo das sementes; acima de ~5%, o item 1 compensa.

## O que foi verificado e o que não foi

Verificado sem GPU e sem os arquivos licenciados, com dados sintéticos:
- extração do MediaPipe;
- conversão para o formato OpenPose, conferida no gerador de mapas de calor do próprio SynLibras (30 canais, alinhados ao recorte);
- perturbação, DTW, limiares e relatório;
- renderização no Blender com a malha modelo do SMPL-X (câmera, cores por parte, fundo);
- recuperação dos parâmetros a partir das malhas, com erro abaixo de 1 mm;
- execução do notebook inteiro com geradores e modelos simulados.

**Não** foi possível executar aqui o SynLibras com o checkpoint real, o DexAvatar e os modelos do ASL Citizen. Os pontos de atenção são estes:
- **DexAvatar:** o código publicado depende de um `sapiens.pkl` que nenhum script gera, e o script do Sapiens ignora `--input` e `--output`. Por isso, `smplx_pipeline.rodar_dexavatar` roda as quatro etapas diretamente e faz essa conversão. Se o formato esperado divergir, o erro aparece no log `log_4_otimizacao.txt`.
- **SynLibras:** foi treinado com quadros do **RWTH-PHOENIX-Weather 2014** (fundo cinza, roupa escura) e testado em LIBRAS. A aparência gerada tende ao domínio do PHOENIX, e o controle mostra o tamanho desse efeito. Isso também corrige a proposta: no Quadro 7, "nativo para LIBRAS" deve virar algo como "treinado no PHOENIX-2014 e avaliado em LIBRAS".
- **MediaPipe:** na primeira execução, ele baixa o modelo de pose pesado (`model_complexity: 2`), então precisa de internet nesse momento.
- **Limiares:** são calibrados com a própria amostra. Com poucas glosas e poucos sinalizadores, eles variam; registre o tamanho da amostra junto com os resultados.
