# 8. Fit final

Pacote: `Analysis/FINAL_FIT`. Entrada: `python run_final_fit.py --channel <CH|all>` (regra `final_fit_<CH>`). Config: `FINAL_FIT/final_fit.yaml`. Modelo de massa: `fits/mass_model.yaml`, o mesmo do sPlot e do MVA (ver [11_modelo_de_massa.md](11_modelo_de_massa.md)). O fit por categorias está em `final_fit/catfit.py`.

## Por que bloco × carga

No dado, a posição e a largura do pico mudam com a carga do B e com o bloco de run:
- **com a carga**, porque o viés na curvatura dos traços tem o sinal da carga. O μ de B⁻ sai uns 5 MeV acima do de B⁺, e a forma também muda: o B⁻ puxa para a direita e o B⁺ para a esquerda;
- **com o bloco**, porque o alinhamento muda de um período para outro.

Com uma forma só para B⁻ e B⁺ e para todos os blocos, sobra estrutura nos pulls: o χ²/ndf do KKK chegava a 6.6. Por isso o fit final é **um fit simultâneo em que cada categoria é um bloco de run × carga**.

## O que faz

1. **Forma do sinal** no MC depois do corte do MVA (`l5_mc_<CH>_mvacut*`), sem peso (`signal_mc_weight: true` usa o `w_mc`). O MC de todos os blocos dá o fit de partida, e o MC de cada bloco dá a forma das categorias dele. A forma de cada peaking vem do MC do cross-feed.
2. **Fit de partida:** todas as cargas e blocos juntos. Ele escolhe o combinatório (exp ou exp2) e tira os peakings sem rendimento. Depois vem um fit simples por bloco, que serve de chute.
3. **Fit simultâneo bloco × carga.** Cada parâmetro de forma fica num grupo (`simultaneous` no `final_fit.yaml`):

   | grupo | parâmetros (padrão) | um valor por |
   |---|---|---|
   | `per_category` | `mu`, `scale` | bloco × carga |
   | `per_charge` | as caudas livres do sinal (`a1`, `a2`, `n1`, `n2`) | carga, comum aos blocos |
   | `per_block` | nenhum (por exemplo `[slope, f_comb]`) | bloco, comum às cargas |
   | o resto | o combinatório (`slope`, `slope2`, `f_comb`) e a forma dos peakings (`peak_shift`, `peak_stretch`, `peak_scale`) | comum a tudo |

   O combinatório separado por bloco não melhorou o χ² nos testes e deixou o fit inválido em dois de três canais, porque o combinatório depois do MVA é pequeno. Com `per_block` preenchido, se o fit sair inválido, ele é refeito com esses parâmetros comuns aos blocos, e o log avisa.

   - **Rendimentos:** N por espécie e bloco, e **A_raw por espécie, comum aos blocos**. N(b, B⁻) = N_b (1 + A)/2 e N(b, B⁺) = N_b (1 − A)/2.
   - **Parâmetros do sinal a mais:** `extra_float_tails` solta parâmetros do sinal só no fit final, além das `float_tails` do modelo de massa:
     - no KKK, a largura e a fração da gaussiana central (`sigG`, `fG`), comuns a tudo; com 700 mil eventos de sinal e o fundo minúsculo, a forma do miolo do MC não basta;
     - no PIPIPI, a cauda da direita (`a2`); a da esquerda fica fixa, porque o peaking Kππ → πππ está ali.
   - **Parâmetros fixos:** `simultaneous.fixed` fixa qualquer parâmetro, por exemplo `{A_xf_KPIPI: 0.0}`.
   - **Carga:** vem de `B_CHARGE` (ou do sinal de `B_ID`).
4. **B⁻ e B⁺ sozinhos** (`separate_charges`): o mesmo fit com os blocos de uma carga só, sem A_raw. A diferença μ(B⁻) − μ(B⁺) vai para o summary.

Todos os plots são **projeções do fit simultâneo**: a soma das categorias de cada painel. O χ²/ndf soma os histogramas de cada categoria (bins com esperado ≥ 5) e desconta os parâmetros livres. No plot de um bloco, entram só as categorias e os parâmetros daquele bloco.

O teto do eixo y sobe até a caixa de texto e a legenda ficarem acima dos dados e da curva do fit.

## Saídas (`RESULTS_FINAL_FIT/<CH>/`)

| arquivo | conteúdo |
|---|---|
| `mass/FIT_SIMULTANEOUS_<CH>[_log].pdf` | B⁻ e B⁺ lado a lado, colados e com o mesmo eixo y. A caixa traz N_sig por carga, μ por carga (média dos blocos pesada pelo sinal), χ²/ndf e A_raw |
| `mass/FIT_ALL_<CH>[_log].pdf` | o mesmo fit, com as duas cargas somadas |
| `blocks/FIT_ALL_<CH>_<bloco>[_log].pdf` | o mesmo fit, num bloco de run |
| `charges/FIT_<MINUS\|PLUS>_ONLY_<CH>[_log].pdf` | B⁻ e B⁺ ajustados sozinhos |
| `control/FIT_MC_SIGNAL_<CH>[_log].pdf`, `control/FIT_PEAK_<SRC>_to_<CH>.pdf` | forma do sinal e dos peakings no MC |
| `summary/final_fit_<CH>.yaml` | A_raw, N_sig (total, B⁻, B⁺), χ²/ndf, parâmetros de cada categoria, por bloco (N_sig, μ e `scale` de cada carga, χ²/ndf, MC de sinal), B⁻ e B⁺ sozinhos, fit de partida |
| `dalitz/DALITZ_<DATA\|MC>_<CH>.pdf` | Dalitz por carga (`dalitz: false` desliga) |
