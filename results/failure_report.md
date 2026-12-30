# Failure analysis (dev, 34 shallow rewrites)

## HumanEval/81  dfg_canon=0.22  tok3n_canon=0.36
Changes: loop_idiom (for/while count); if/else structure; extra variables/assignments; statements collapsed; comparison operators differ  
Missing nodes: ATTRIBUTE x10, CALL x10, COMPARE:Lt x10, IF x9  
Extra nodes: TUPLE x12, ASSIGN x5, CONST:bool x2, LIST x1

Original:
```python
def numerical_letter_grade(grades):
    letter_grade = []
    for gpa in grades:
        if gpa == 4.0:
            letter_grade.append('A+')
        elif gpa > 3.7:
            letter_grade.append('A')
        elif gpa > 3.3:
            letter_grade.append('A-')
        elif gpa > 3.0:
            letter_grade.append('B+')
        elif gpa > 2.7:
            letter_grade.append('B')
        elif gpa > 2.3:
            letter_grade.append('B-')
        elif gpa > 2.0:
            letter_grade.append('C+')
        elif gpa > 1.7:
            letter_grade.append('C')
        elif gpa > 1.3:
            letter_grade.append('C-')
        elif gpa > 1.0:
            letter_grade.append('D+')
        elif gpa > 0.7:
            letter_grade.append('D')
        elif gpa > 0.0:
            letter_grade.append('D-')
        else:
            letter_grade.append('E')
    return letter_grade
```
Rewrite:
```python
def numerical_letter_grade(grades):
    results = []
    thresholds = [(4.0, 'A+'), (3.7, 'A'), (3.3, 'A-'), (3.0, 'B+'), (2.7, 'B'), (2.3, 'B-'), (2.0, 'C+'), (1.7, 'C'), (1.3, 'C-'), (1.0, 'D+'), (0.7, 'D'), (0.0, 'D-')]
    for score in grades:
        assigned = False
        if score == 4.0:
            results.append('A+')
            continue
        for limit, label in thresholds[1:]:
            if score > limit:
                results.append(label)
                assigned = True
                break
        if not assigned:
            results.append('E')
    return results
```

## HumanEval/156  dfg_canon=0.26  tok3n_canon=0.23
Changes: loop_idiom (for/while count); if/else structure; statements collapsed; comparison operators differ  
Missing nodes: SUBSCRIPT x3, CONST:int x2, LIST x2, WHILE x2  
Extra nodes: TUPLE x14, FOR x1, IF x1, COMPARE:Lt x1

Original:
```python
def int_to_mini_roman(number):
    num = [1, 4, 5, 9, 10, 40, 50, 90, 100, 400, 500, 900, 1000]
    sym = ['I', 'IV', 'V', 'IX', 'X', 'XL', 'L', 'XC', 'C', 'CD', 'D', 'CM', 'M']
    i = 12
    res = ''
    while number:
        div = number // num[i]
        number %= num[i]
        while div:
            res += sym[i]
            div -= 1
        i -= 1
    return res.lower()
```
Rewrite:
```python
def int_to_mini_roman(number):
    val_map = ((1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I'))
    output_str = ''
    remaining = number
    for value, symbol in val_map:
        count = remaining // value
        if count > 0:
            output_str += symbol * count
            remaining %= value
    return output_str.lower()
```

## HumanEval/120  dfg_canon=0.31  tok3n_canon=0.54
Changes: builtin calls differ; extra variables/assignments  
Missing nodes: LIST x1, ATTRIBUTE x1, CALL x1, UNARY:USub x1  
Extra nodes: CALL:list x1, CALL:sorted x1, ASSIGN x1, CALL:len x1

Original:
```python
def maximum(arr, k):
    if k == 0:
        return []
    arr.sort()
    ans = arr[-k:]
    return ans
```
Rewrite:
```python
def maximum(arr, k):
    if not k:
        return list()
    sorted_data = sorted(arr)
    result_slice = sorted_data[len(sorted_data) - k:]
    return result_slice
```

## HumanEval/91  dfg_canon=0.32  tok3n_canon=0.29
Changes: loop_idiom (for/while count); comprehension added/removed; builtin calls differ; if/else structure; extra variables/assignments  
Missing nodes: COMP_FOR x1, SLICE x1, SUBSCRIPT x1, COMPARE:Eq x1  
Extra nodes: ASSIGN x3, ATTRIBUTE x1, CALL x1, FOR x1

Original:
```python
def is_bored(S):
    import re
    sentences = re.split('[.?!]\\s*', S)
    return sum((sentence[0:2] == 'I ' for sentence in sentences))
```
Rewrite:
```python
def is_bored(text_input):
    import re
    pattern = '[.?!]\\s*'
    segments = re.split(pattern, text_input)
    boredom_count = 0
    for segment in segments:
        if segment.startswith('I '):
            boredom_count += 1
    return boredom_count
```

## HumanEval/44  dfg_canon=0.33  tok3n_canon=0.25
Changes: builtin calls differ; if/else structure; extra variables/assignments; comparison operators differ  
Missing nodes: COMPARE:Lt x1, CALL:str x1, BINOP:Add x1  
Extra nodes: IF x2, FORMATTEDVALUE x2, CONST:str x1, ASSIGN x1

Original:
```python
def change_base(x, base):
    ret = ''
    while x > 0:
        ret = str(x % base) + ret
        x //= base
    return ret
```
Rewrite:
```python
def change_base(x, base):
    output_str = ''
    if x == 0:
        return '0'
    while True:
        remainder = x % base
        output_str = f'{remainder}{output_str}'
        x //= base
        if x <= 0:
            break
    return output_str
```

## HumanEval/78  dfg_canon=0.35  tok3n_canon=0.40
Changes: builtin calls differ  
Missing nodes: CONST:int x2, TUPLE x1, ASSIGN x1, WHILE x1  
Extra nodes: SET x1, FOR x1

Original:
```python
def hex_key(num):
    primes = ('2', '3', '5', '7', 'B', 'D')
    total = 0
    for i in range(0, len(num)):
        if num[i] in primes:
            total += 1
    return total
```
Rewrite:
```python
def hex_key(num):
    count = 0
    prime_hex_chars = {'2', '3', '5', '7', 'B', 'D'}
    for char in num:
        if char in prime_hex_chars:
            count += 1
    return count
```

## HumanEval/128  dfg_canon=0.40  tok3n_canon=0.22
Changes: loop_idiom (for/while count); comprehension added/removed; builtin calls differ; if/else structure; extra variables/assignments; size changed >30%  
Missing nodes: PARAM x1, COMPARE:In x1, LAMBDA x1, CALL:filter x1  
Extra nodes: CONST:int x6, ASSIGN x6, IF x3, COMPARE:Eq x2

Original:
```python
def prod_signs(arr):
    if not arr:
        return None
    prod = 0 if 0 in arr else (-1) ** len(list(filter(lambda x: x < 0, arr)))
    return prod * sum([abs(i) for i in arr])
```
Rewrite:
```python
def prod_signs(data):
    if len(data) == 0:
        return None
    total_magnitude = 0
    negative_count = 0
    contains_zero = False
    for val in data:
        if val == 0:
            contains_zero = True
        elif val < 0:
            negative_count += 1
        total_magnitude += abs(val)
    if contains_zero:
        return 0
    sign_multiplier = 1 if negative_count % 2 == 0 else -1
    return sign_multiplier * total_magnitude
```

## HumanEval/21  dfg_canon=0.40  tok3n_canon=0.40
Changes: loop_idiom (for/while count); comprehension added/removed; extra variables/assignments; size changed >30%  
Missing nodes: COMP_FOR x1, LISTCOMP x1  
Extra nodes: ASSIGN x2, LIST x1, FOR x1, ATTRIBUTE x1

Original:
```python
def rescale_to_unit(numbers):
    min_number = min(numbers)
    max_number = max(numbers)
    return [(x - min_number) / (max_number - min_number) for x in numbers]
```
Rewrite:
```python
def rescale_to_unit(numbers):
    upper_bound = max(numbers)
    lower_bound = min(numbers)
    span = upper_bound - lower_bound
    normalized_data = []
    for val in numbers:
        normalized_data.append((val - lower_bound) / span)
    return normalized_data
```

## HumanEval/67  dfg_canon=0.41  tok3n_canon=0.44
Changes: builtin calls differ; extra variables/assignments  
Missing nodes: CALL:list x1, ATTRIBUTE x1, CONST:str x1, CALL x1  
Extra nodes: ASSIGN x3, CONST:int x1, BINOP:Add x1

Original:
```python
def fruit_distribution(s, n):
    lis = list()
    for i in s.split(' '):
        if i.isdigit():
            lis.append(int(i))
    return n - sum(lis)
```
Rewrite:
```python
def fruit_distribution(s, n):
    total_non_mango = 0
    tokens = s.split()
    for token in tokens:
        if token.isnumeric():
            total_non_mango += int(token)
    result = n - total_non_mango
    return result
```

## HumanEval/161  dfg_canon=0.43  tok3n_canon=0.37
Changes: loop_idiom (for/while count); builtin calls differ; if/else structure; statements collapsed  
Missing nodes: CONST:int x4, ASSIGN x4, BINOP:Add x2, CALL:list x1  
Extra nodes: ATTRIBUTE x3, CALL x3, CONST:bool x2, LIST x1

Original:
```python
def solve(s):
    flg = 0
    idx = 0
    new_str = list(s)
    for i in s:
        if i.isalpha():
            new_str[idx] = i.swapcase()
            flg = 1
        idx += 1
    s = ''
    for i in new_str:
        s += i
    if flg == 0:
        return s[len(s)::-1]
    return s
```
Rewrite:
```python
def solve(s):
    has_alpha = False
    modified_chars = []
    for char in s:
        if char.isalpha():
            has_alpha = True
            modified_chars.append(char.swapcase())
        else:
            modified_chars.append(char)
    result = ''.join(modified_chars)
    if not has_alpha:
        return result[::-1]
    return result
```

## HumanEval/126  dfg_canon=0.45  tok3n_canon=0.22
Changes: loop_idiom (for/while count); comprehension added/removed; builtin calls differ; if/else structure; extra variables/assignments; comparison operators differ  
Missing nodes: COMP_FOR x3, GENERATOREXP x2, TUPLE x1, LISTCOMP x1  
Extra nodes: ASSIGN x2, COMPARE:Lt x2, DICT x1, FOR x1

Original:
```python
def is_sorted(lst):
    count_digit = dict([(i, 0) for i in lst])
    for i in lst:
        count_digit[i] += 1
    if any((count_digit[i] > 2 for i in lst)):
        return False
    if all((lst[i - 1] <= lst[i] for i in range(1, len(lst)))):
        return True
    else:
        return False
```
Rewrite:
```python
def is_sorted(lst):
    freq_map = {}
    for val in lst:
        freq_map[val] = freq_map.get(val, 0) + 1
    for val in freq_map:
        if freq_map[val] > 2:
            return False
    is_ascending = True
    idx = 1
    while idx < len(lst):
        if lst[idx] < lst[idx - 1]:
            is_ascending = False
            break
        idx += 1
    return is_ascending
```

## HumanEval/71  dfg_canon=0.47  tok3n_canon=0.46
Changes: comparison operators differ  
Missing nodes: COMPARE:LtE x3, BOOL:Or x1  
Extra nodes: COMPARE:Lt x3, BOOL:And x1, UNARY:Not x1

Original:
```python
def triangle_area(a, b, c):
    if a + b <= c or a + c <= b or b + c <= a:
        return -1
    s = (a + b + c) / 2
    area = (s * (s - a) * (s - b) * (s - c)) ** 0.5
    area = round(area, 2)
    return area
```
Rewrite:
```python
def triangle_area(a, b, c):
    if not (a + b > c and a + c > b and (b + c > a)):
        return -1
    semi_perimeter = (a + b + c) / 2
    val = semi_perimeter * (semi_perimeter - a) * (semi_perimeter - b) * (semi_perimeter - c)
    result = val ** 0.5
    return round(result, 2)
```

