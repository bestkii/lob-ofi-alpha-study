# Size, selection and liquidation

This exploratory protocol follows the original 100, 10,000, 50,000 and 200,000 USDT results. It uses only the one-second frozen signal and 200 ms aggressive symmetric fixed exit, at 2 bp per side. All estimates are per completed position unless a different denominator is explicit. The goal is to distinguish different signals from different prices on a given signal.

Compare order sizes of 100, 250, 500, 1,000, 2,000, 2,500, 5,000, 7,500, 10,000, 15,000, 20,000, 25,000, 35,000, 50,000, 75,000, 100,000, 150,000 and 200,000 USDT. Preserve displayed ten-level limits. If an exit is too large, wait for the first sufficient complete publication, allowing reservations to extend through midnight. An unresolved month-end exposure makes the path unpriced. Verify the four original sizes on both assets against the locked replay.

The 100 USDT reference filled and closed on schedule at every one-second trigger in this sample. Verify this identity before attributing changes. For each larger amount, compute five consecutive pooled net outcomes.

1. Reference outcomes across all triggers.
2. Reference outcomes restricted to triggers with sufficient displayed entry value for the larger order.
3. Reference outcomes restricted to orders the larger path actually completed under its own reservations.
4. The same 100 USDT trades closed at the larger order's actual liquidation times.
5. The actual larger-size outcomes after sweeping the book.

Successive differences give the entry selection, reservation selection, liquidation timing and joint entry/exit depth contributions. Their sum must equal the total change. The 100 USDT comparison at the delayed exit is a valuation on that same book. It does not generate a separately tradable overlapping strategy. Pair three-day calendar blocks across amounts, recomputing the conditional means inside each draw. Preserve each realized reservation path when resampling days. Report sparse support and the share of selected triggers as well as net outcomes. No size is selected.
