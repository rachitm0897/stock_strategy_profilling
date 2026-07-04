# Implementation notes

## Why unsupported strategies remain visible

The catalogue contains strategies that require specialised data such as historical news sentiment, institutional holdings, short interest, management guidance or custom alternative data. The prototype checks every strategy but only backtests a strategy when all fields used by its filters and ranking factors are present.

This avoids assigning scores to a strategy using substituted or invented data.

## Long-only and long-short variants

When a strategy permits both variants:

- long-only selects the highest-ranked ten eligible stocks;
- long-short selects the highest-ranked ten stocks and the lowest-ranked ten stocks;
- total gross exposure is one by default;
- both sides are equally weighted;
- transaction costs are applied to absolute portfolio turnover.

## Hourly handling

Strategies initially labelled `Now` use the hourly feature panel when it exists. Their holding periods, signal decay and entry-delay tolerance are converted back into trading-day units before bucket assignment.

## Human approval

A discovered strategy is not added to the permanent catalogue automatically. The reviewer can approve or reject it in Streamlit. Approved records are promoted on the next pipeline run or by pressing the promotion button.
