# agentic-poa-lab

Mô phỏng bài báo **"Price of Anarchy in First-Price Agentic Markets
under Distributional Ambiguity"** (Andrey Pudovikov, Baoxiang Wang,
Hongyuan Zha, arXiv:2612.26081, nộp 16/12/2026): đấu giá first-price
gán yêu cầu cho các nhà cung cấp mô hình, mỗi nhà cung cấp biết giá
trị của mình và tối đa hoá lợi nhuận kỳ vọng **xấu nhất** trên các
forecast chứa luật điều kiện thật của đối thủ. Độ bao phủ `κ` yêu cầu
mỗi forecast gán cho mọi sự kiện ít nhất `κ` lần xác suất thật. Phần
phúc lợi sắc ở cân bằng robust chính xác là `p_κ`, nghiệm duy nhất của

```
-log(1-p) - (1-κ)p = κ        (Eq. 8)
```

bằng 0 tại `κ=0`, tăng như `√(2κ)` gần 0, đạt mốc Bayesian `1-1/e ≈
0,632` tại `κ=1`; ba nhà cung cấp đủ để tiệm cận cận ở mọi `κ`.

> English summary: a toy-scale simulation of the sharp price of
> anarchy for first-price agentic markets under distributional
> ambiguity. The `p_κ` curve (Eq. 8), the three-provider tightness
> construction of Proposition 3 with its adverse forecast `Q*`, a
> self-contained LP oracle for robust (maximin) best responses and
> for the market-specific allocation bound (Eq. 15), the controlled
> shift example of Appendix C.2, and stress tests: independent vs
> perfectly correlated twins, tie rules, approximate-equilibrium
> penalty (Theorem 4), forecast misspecification, category pooling.

## Cài đặt những gì

- **Đường cong sắc `p_κ`** (bisection trên Eq. 8), cận yếu bid cố định
  `1-exp(-κ)`, hệ số phạt xấp xỉ `C_κ = -log(1-p_κ)/κ` và cận
  Theorem 4 `p_κ - n·C_κ·ε/M`.
- **Chứng nhân chặt ba người** (Proposition 3, Appendix B): giá trị
  `(1,T,T)`, bid cân bằng `(0,T,T)`, người 1 thắng hoà,
  `T = h·ceil(X/h)`, `h=1/N`, `X` có CDF `F(t)=a/g(t)` trên `[0,p]`
  với `g(b)=κ(1-b)/(κ+(1-κ)b)`, `a=g(p)`; tập mơ hồ của người 1 là
  đoạn thẳng nối luật thật với luật bất lợi
  `Q* = κ·P + (1-κ)[a·δ₀ + (1-a)·δ₁]`. Kiểm chứng: phúc lợi nằm
  trong `[p_κ, p_κ+1/N]`, mọi deviation bị `Q*` chặn ở đúng `a`,
  coverage của `Q*` bằng đúng `κ`, bất đẳng thức Lemma 2 (Eq. 10).
- **Oracle LP tự cài** (simplex Bland hai pha, không thư viện ngoài):
  best response robust dạng maximin trên hỗn hợp bid, và cận phân bổ
  Eq. (15) tối thiểu hoá phúc lợi dưới ràng buộc khích lệ nâng bid
  cho một thị trường cụ thể (kể cả khi forecast bỏ sót luật thật).
- **Ví dụ dịch chuyển có kiểm soát** (Appendix C.2): `T ∈ {0, 1/2, 1}`,
  hai luật thành phần `F_C, F_S`, fixed-prior `w=0,7` vs robust
  `[0,5; 0,9]` vs informed, coverage `κ(w)` từng `w`.
- **Họ thị trường ngẫu nhiên tương quan** + chiến lược đơn giản
  (truthful, shade đều/lệch, bid 0) làm đối chứng ngoài cân bằng.

## Phát hiện chính (benchmark 16 bảng, ~0,5 giây)

- **Deviation "nâng bid dưới ngưỡng" đáng giá bậc độ lớn ở `κ` nhỏ**:
  `p_κ` gấp 43× cận bid cố định `1-exp(-κ)` tại `κ=0,001`
  (0,0431 vs 0,0010), gấp 5,1× tại `κ=0,05` (0,2495 vs 0,0488),
  còn 1,36× tại `κ=0,5`; hai cận chỉ gặp nhau ở hai đầu `κ=0,1`.
  Tỉ số `p_κ/√(2κ)` = 0,964 / 0,894 / 0,789 tại `κ` = 0,001 / 0,01 /
  0,05 — dạng `√(2κ)` chỉ thật sự sát dưới `κ≈0,001`.
- **Chứng nhân chặt hội tụ như `0,32–0,44/N`**, nhanh hơn trần `1/N`
  của Proposition 3 khoảng 2,5×: gap·N ≈ 0,435 / 0,379 / 0,349 /
  0,316 tại `κ` = 0,05 / 0,25 / 0,5 / 1. Phúc lợi liên tục
  `a + E[X]` bằng đúng `p_κ` tới 1e-6 khi tích phân số.
- **Một forecast bất lợi xoá sạch cám dỗ deviation khổng lồ**: dưới
  luật thật, người 1 bid tối ưu ≈ `p_κ` lãi 0,750 tại `κ=0,05` —
  gấp 5,7× lợi cân bằng `a=0,131` — nhưng dưới `Q*` cùng bid đó lãi
  0,1306 ≤ `a`, và mọi bid đều bị `Q*` chặn ở đúng `a` (gain robust
  đo được ~1e-17). Lemma 2 gần như chặt trên chứng nhân: slack
  `a - g(b)·Pr(R<b)` dưới 0,0006 với mọi `b < p`, chỉ lỏng khi
  `b > p` (0,098 tại b=0,6).
- **Cận phân bổ Eq. (15) bằng đúng phúc lợi thật trừ `ε`** trên
  chứng nhân (LP = 0,624160 = W tại κ=0,5, N=4; dốc đúng 1 theo ε),
  trong khi cận phổ quát Theorem 4 tại ε=0,01 chỉ cho 0,490 và
  lowest-value assignment cho 0,322. Cận theo thị trường mạnh hơn
  hẳn cận theo `κ` đơn thuần — đúng tinh thần phần thực nghiệm của
  bài báo (nâng sàn 0,1–44,9 điểm phần trăm).
- **Tương quan sinh đôi là chịu lực, độc lập thì sụp**: giữ nguyên
  biên của `T` nhưng cho hai rival độc lập, best response của người
  1 đưa phúc lợi lên 0,998–1,000 (so với 0,442–0,633 khi tương quan
  hoàn hảo) vì `P(max=0)=a²` thay vì `a`. Ngược lại chỉ **một** rival
  thì bid-giá-trị không còn là best response (rival T=0,4 hạ bid
  xuống ε lãi 0,399) — đó là lý do cần đúng ba nhà cung cấp; thêm
  twin thứ ba, tư không đổi gì.
- **Robust thắng cả informed về phúc lợi trong ví dụ dịch chuyển**:
  hỗn hợp robust (1/5 bid thấp, 4/5 bid cao, đúng bài báo) cho phúc
  lợi 0,968–0,992 trên `w ∈ [0,5; 0,9]`, cao hơn fixed-prior
  (0,840–0,960) và cao hơn cả informed (0,900–0,960 khi `w ≥ 0,7`)
  vì informed tối đa lợi nhuận bằng bid thấp chứ không tối đa phúc
  lợi. Coverage tại các `w` này chỉ 0,25–0,58 nên sàn `p_κ`
  0,44–0,56 nằm xa dưới phúc lợi thật.
- **Phạt xấp xỉ nổ ở `κ` nhỏ**: `C_κ` = 13,5 / 5,7 / 2,3 / 1,5 / 1,0
  tại `κ` = 0,01 / 0,05 / 0,25 / 0,5 / 1; dung sai lợi nhuận
  ε=0,0025 (mức bài báo dùng) đã ăn mất 80% cận tại `κ=0,01`
  (0,126 → 0,025) nhưng chỉ 1,2% tại `κ=1`. Muốn giữ nửa cận cần
  ε ≤ 0,0016 tại κ=0,01 so với 0,105 tại κ=1.
- **Bỏ sót luật thật phá sàn**: giữ nguyên chiến lược bid 0 của
  chứng nhân nhưng luật thật của `T` là đều trên lưới, phúc lợi
  0,229 / 0,277 tại κ thiết kế 0,25 / 0,5 — dưới hẳn `p_κ`
  0,440 / 0,536. Truth inclusion không phải giả thiết kỹ thuật.
  Quy tắc hoà cũng chịu lực: người 1 thua hoà tại 0 thì phúc lợi
  bid-0 tụt đúng `a` (0,442 → 0,200 tại κ=0,25) và bid ε trở thành
  deviation có lãi.
- **Shade đều vẫn hiệu quả, shade lệch mới phá**: trên thị trường
  ngẫu nhiên, truthful và shade 2/3 đều đạt tỉ lệ phúc lợi 1,000 ở
  mọi mức tương quan; shade lệch (1; 0,5; 0,25) tụt 0,854 khi độc
  lập và chỉ về 1,000 khi tương quan hoàn hảo. Phần phúc lợi của
  chứng nhân chia doanh thu 42–48% / lợi người 1 52–58% / lợi rival
  đúng 0 — rival bid giá trị nên không giữ lại gì.

## Chạy

```bash
python3 -m unittest discover -s tests   # 23 test
python3 benchmarks/bench_agentic_poa.py  # 16 bảng
```

Python thuần ≥ 3.10, không phụ thuộc ngoài.

## Nguồn

- Pudovikov, Wang, Zha, "Price of Anarchy in First-Price Agentic
  Markets under Distributional Ambiguity", arXiv:2612.26081
  (abstract + full text HTML, đọc 19/12/2026).
- Số liệu EmbedLLM/xRouteBench của bài báo không tái lập ở đây
  (không có dữ liệu); phần mô phỏng là các đối tượng lý thuyết
  Eq. 8/10/13/15, Proposition 3 và ví dụ Appendix C.2.
