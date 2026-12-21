# Selection
This section provides information about the Run 3 datasets and outlines all selection criteria applied to both data and simulation samples.

## Initial datasets
Following the same nomenclature as Run 2, the stripping datasets are available in our analysis repository on the Analysis Production page:

https://lhcb-productions.web.cern.ch/ana-prod/productions/?wg=bnoc&analysis=cbpf_hhh

Currently, we have all 2024 data samples, as well as the initial and second campaign data samples from 2025.

For simulation, blocks 7 and 8 samples from 2024 are available for each of the six HHH channels. 

The table below lists the corresponding luminosity for each available campaign.


| Year | Campaign                   | Luminosity \[fb⁻¹]              |
| ---- | -------------------------- | ------------------------------- |
| 2024 | Sprucing24c2a Up           | $2.3448595788 \pm 0.1406915747$ |
| 2024 | Sprucing24c2a Down         | $0.8469164470 \pm 0.0508149868$ |
| 2024 | Sprucing24c2a Up Excl UT   | $0.2517088401 \pm 0.0151025304$ |
| 2024 | Sprucing24c2a Down Excl UT | $0.1714243466 \pm 0.0102854608$ |
| 2024 | Sprucing24c3a Up           | $1.0914236337 \pm 0.0654854180$ |
| 2024 | Sprucing24c3a Down         | $0.9286637852 \pm 0.0557198271$ |
| 2024 | Sprucing24c4a Up           | $0.4162491876 \pm 0.0249749513$ |
| 2024 | Sprucing24c4a Down         | $0.6962158423 \pm 0.0417729505$ |
| **Total 2024** | |$6.75 \pm 0.18$| 
|2025  |Sprucing25c1 Up|  $0.37$|
|2025  |Sprucing25c1 Down| $1.44$ |
|2025  |Sprucing25c2 Down| $3.32$ |
| **Total 2025** | | $5.13$ | 
| **Total 2024+2025**| | $11.88$ 


Data samples are can be found at the path below and can be accessed on Focus1000.

```
/data1000/lhcb_beauty/juan_leite/BToHHH_Run3_Samples/Data
```

Samples are splitted by sprucing campaigns.

```
sprucing2024c2_md  sprucing2024c2_md_excl_ut  
sprucing2024c2_mu  sprucing2024c2_mu_excl_ut  
sprucing2024c3_md  sprucing2024c3_mu  
sprucing2024c4_md  sprucing2024c4_mu  
sprucing2025c1_md  sprucing2025c1_mu  
sprucing2025c2_md
```

In each folder, you will find two types of samples, with filenames ending in either `loosesel` or `run2sel`.

- **LooseSel samples** are selected using the criteria defined in `Selection/Cuts/BaseSel_BToHHH_loose.yaml`.
- **Run2Sel samples** are selected with cuts similar to those applied in Run 2. The corresponding selection files can be found at `Selection/Cuts/BaseSel_BTo{KKK,KPIK,KPIPI,PIPIPI}_Run2.yaml`.

You can open all files in a single RDataframe using the script:

```python
import ROOT

df = ROOT.RDataFrame("DecayTree", "/data1000/lhcb_beauty/juan_leite/BToHHH_Run3_Samples/sprucing*/BToKKK_*.root")

c = ROOT.TCanvas()
h = df.Histo1D(("hist","",100,5000,5700),"B_MKKK")
h.Draw()
c.Update()
c.Draw()
```
**For the BToKPIPI and BToKPIK channels, please use variables with `MPIKPI` and `MKPIK` in their names, respectively, when selecting the relevant mass distributions.**

MC samples are can be found at the path below and can alse be accessed on Focus1000.

```
/data1000/lhcb_beauty/juan_leite/BToHHH_Run3_Samples/MC
```

There are tree types of samples: no sel, loose sel and tightsel.

loose and tight sel use the same respective selections applied on data. 

