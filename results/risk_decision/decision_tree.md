# Decision tree learned on the validation period

Loss L(k) = F + k*M; k = cost of a missed Q99 exceedance relative to a false alarm.

- if 0.5 <= k <= 0.997: use **3x @ 1.2xQ99**
- if 1.006 <= k <= 1.42: use **3x @ 1.1xQ99**
- if 1.433 <= k <= 2.985: use **10x @ 1.1xQ99**
- if 3.012 <= k <= 12.51: use **3x @ 1xQ99**
- if 12.621 <= k <= 33.393: use **10x @ 0.8xQ99**
- if 33.69 <= k <= 100: use **10x @ 0.7xQ99**
