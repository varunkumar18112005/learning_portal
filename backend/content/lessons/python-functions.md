---
slug: python-functions
summary: "A function is a set of steps with a name. Learn to make one, give it values, and get an answer back, one small step at a time."
difficulty: beginner
minutes: 35
prerequisites: [python-loops]
visualizations: []
next: python-strings
tags: [python, functions, parameters, args, kwargs, scope, closures, docstrings]
practice:
  - q: "Write a function triple(n) that returns a number multiplied by 3. Use it to print triple(4)."
    solution: "def triple(n):\n    return n * 3\n\nprint(triple(4))  # 12"
  - q: "Write a function is_even(n) that returns True for an even number and False for an odd number."
    solution: "def is_even(n):\n    return n % 2 == 0\n\nprint(is_even(4))  # True\nprint(is_even(7))  # False"
  - q: "Write a function to_fahrenheit(celsius). The rule is: multiply by 9, divide by 5, then add 32."
    solution: "def to_fahrenheit(celsius):\n    return celsius * 9 / 5 + 32\n\nprint(to_fahrenheit(37))"
  - q: "Write a function largest(a, b) that returns the larger of two numbers. Use if and else."
    solution: "def largest(a, b):\n    if a > b:\n        return a\n    else:\n        return b\n\nprint(largest(3, 8))  # 8"
interview:
  - q: "What is the difference between a parameter and an argument?"
    a: "A parameter is the name in the function definition, such as name in def greet(name). An argument is the real value you give when you call it, such as 'Asha' in greet('Asha')."
  - q: "What is the difference between print and return?"
    a: "print shows a value on the screen. return gives the value back to the place that called the function, so it can be saved or used in another calculation. A function without return gives back None."
  - q: "Explain *args and **kwargs."
    a: "*args collects any number of extra values in a tuple. **kwargs collects any number of extra named values in a dictionary. They are useful when you do not know in advance how many values will be given."
  - q: "Why should you not use a list as a default value?"
    a: "Python makes the default list only once, when the function is defined. Every call then shares the same list, so items from earlier calls are still in it. Use None as the default and make a new list inside the function."
quiz:
  - kind: mcq
    prompt: "Which line makes a function called greet?"
    options: ["greet():", "def greet():", "function greet", "call greet()"]
    answer: 1
    explanation: "def makes (defines) a function. greet() alone would run it."
  - kind: mcq
    prompt: "What does this print?  def add(a, b): return a + b   and then   print(add(2, 3))"
    options: ["2 3", "5", "None", "add(2, 3)"]
    answer: 1
    explanation: "a is 2 and b is 3. The function returns 5, and print shows it."
  - kind: mcq
    prompt: "A function has no return. What does it give back?"
    options: ["0", "None", "An empty text", "An error"]
    answer: 1
    explanation: "None means 'no value'."
  - kind: mcq
    prompt: "def make_tea(sugar=1): ...   How much sugar does make_tea() use?"
    options: ["0", "1", "It gives an error", "None"]
    answer: 1
    explanation: "No value was given, so Python uses the default value, 1."
  - kind: mcq
    prompt: "total is 10 outside a function. Inside the function, total = 500. What is the outside total after the call?"
    options: ["500", "510", "10", "0"]
    answer: 2
    explanation: "The total inside the function is a separate variable, so the outside one does not change."
---

## [overview] What is a function?

A **function** is a set of steps with a name. You write the steps once. After that, you use the name whenever you want those steps to run.

You have already used functions: `print()`, `len()` and `sum()` are functions that Python gives you. In this lesson you make your own.

Here is the smallest useful function:

```python
def say_hello():
    print("Hello!")

say_hello()
say_hello()
```

```output
Hello!
Hello!
```

There are two separate parts:

1. **Making the function.** `def say_hello():` gives the steps a name. The indented line below it is the step. Nothing is printed yet.
2. **Calling the function.** `say_hello()` with brackets tells Python to run the steps. It is called twice, so `Hello!` is printed twice.

Four words you will see in this lesson:

| Word | Meaning | Example |
|---|---|---|
| **define** | make the function | `def add(a, b):` |
| **call** | run the function | `add(2, 3)` |
| **parameter** | a name for a value the function needs | `a` and `b` |
| **return value** | the answer the function gives back | `5` |

## [why] Why use functions?

- **Write once, use many times.** You do not copy the same lines again and again.
- **Fix in one place.** If the calculation changes, you change only the function.
- **Easier to read.** `bill_total(50, 4)` says what it does.
- **Easier to test.** You can check one small piece at a time.

Later in the course, every step of an AI program (load the data, clean it, train, test) is a function.

## [intuition] Think of a juice machine

A function is like a juice machine:

- You put **fruit in**. These are the parameters.
- The machine **does its work**. This is the code inside the function.
- You get **juice out**. This is the return value.

Put in oranges and you get orange juice. Put in apples and you get apple juice. The machine is the same; only the input changes.

## [technical] Functions in more detail

### The parts of a function

```pysnippet
def function_name(parameter1, parameter2):
    # the steps, indented by 4 spaces
    return answer
```

- `def` starts the function.
- The name should say what the function does, such as `add_tax` or `check_result`.
- The brackets hold the parameters. They can be empty.
- The colon `:` at the end of the line is required.
- `return` ends the function straight away. Lines after it do not run.

### Describe your function

A text in triple quotes on the first line explains the function to other people. It is called a **docstring**.

```pysnippet
def add_tax(price):
    """Return the price with 18% tax added."""
    return price + price * 18 / 100
```

### Say which types you expect

You may write the expected types. These are **type hints**. Python does not force them; they help the reader.

```pysnippet
def add_tax(price: float) -> float:
    return price + price * 18 / 100
```

### Where Python looks for a name

When you use a name inside a function, Python looks for it in this order: inside the function, then in a function around it, then in the main program, then in Python's own names such as `len`. This order is called **LEGB** (Local, Enclosing, Global, Built-in).

### Lists can be changed by a function

If you give a list to a function and the function adds to it, your original list changes too, because both names point to the same list. Give the function a copy with `my_list.copy()` if you do not want that.

## [example] Worked example: a shop bill, one line at a time

A shop needs the total for each customer. The steps are always the same: multiply the price by the quantity.

```python
def bill_total(price, quantity):
    total = price * quantity
    return total

first_bill = bill_total(50, 4)
second_bill = bill_total(120, 2)

print("First bill:", first_bill)
print("Second bill:", second_bill)
```

```output
First bill: 200
Second bill: 240
```

What Python does:

1. `def bill_total(price, quantity):` makes a function that needs two values.
2. `bill_total(50, 4)` calls it. Now `price` is 50 and `quantity` is 4.
3. `total = price * quantity` works out 50 × 4 = 200.
4. `return total` sends 200 back, and it is saved in `first_bill`.
5. The second call does the same steps with 120 and 2, and gives 240.

**Try it:** change the 4 to a 10 and press Run.

## [python] Learn functions step by step

### Step 1: a function with no input

```python
def show_line():
    print("----------")

show_line()
print("My shop")
show_line()
```

```output
----------
My shop
----------
```

The function draws a line. We call it before and after the shop name.

### Step 2: a function with one input

```python
def greet(name):
    print("Hello", name)

greet("Asha")
greet("Ben")
```

```output
Hello Asha
Hello Ben
```

`name` is a parameter. In the first call it holds `"Asha"`. In the second call it holds `"Ben"`.

### Step 3: a function with two inputs

```python
def add(a, b):
    print(a + b)

add(2, 3)
add(10, 20)
```

```output
5
30
```

The values go in order: the first value goes to `a` and the second goes to `b`.

### Step 4: give an answer back with return

```python
def square(number):
    return number * number

answer = square(5)
print(answer)
print(answer + 1)
```

```output
25
26
```

`return` hands the answer back, so you can save it in a variable and use it again.

### Step 5: print and return are different

```python
def add_and_print(a, b):
    print(a + b)

def add_and_return(a, b):
    return a + b

x = add_and_print(2, 3)
y = add_and_return(2, 3)

print("x is", x)
print("y is", y)
```

```output
5
x is None
y is 5
```

- `print` only **shows** a value on the screen. Nothing is saved, so `x` is `None`, which means "no value".
- `return` **gives the value back**, so `y` is 5.

If you need the answer later, use `return`.

### Step 6: a function that decides

```python
def check_result(marks):
    if marks >= 40:
        return "Pass"
    else:
        return "Fail"

print(check_result(72))
print(check_result(35))
```

```output
Pass
Fail
```

You can use `if`, loops and anything else you know inside a function.

### Step 7: a default value

```python
def make_tea(sugar=1):
    print("Tea with", sugar, "spoon(s) of sugar")

make_tea()
make_tea(3)
```

```output
Tea with 1 spoon(s) of sugar
Tea with 3 spoon(s) of sugar
```

`sugar=1` means "use 1 if nobody says anything". The first call gives no value, so Python uses 1.

### Step 8: use the parameter names

```python
def describe_pet(name, animal):
    print(name, "is a", animal)

describe_pet("Tom", "cat")
describe_pet(animal="dog", name="Rex")
```

```output
Tom is a cat
Rex is a dog
```

When you write the names, the order does not matter.

### Step 9: names inside a function stay inside

```python
def make_total():
    total = 500
    print("inside:", total)

total = 10
make_total()
print("outside:", total)
```

```output
inside: 500
outside: 10
```

The `total` inside the function is a different variable from the one outside. The outside one is still 10.

### Step 10: a function with a list

```python
def average(marks):
    total = sum(marks)
    count = len(marks)
    return total / count

print(average([60, 70, 80]))
print(average([90, 100]))
```

```output
70.0
95.0
```

You can pass a whole list as one value.

### Step 11: put functions together

```python
def add_tax(price):
    return price + price * 18 / 100

def show_price(item, price):
    final_price = add_tax(price)
    print(item, "costs", final_price)

show_price("Pen", 10)
show_price("Bag", 500)
```

```output
Pen costs 11.8
Bag costs 590.0
```

`show_price` uses `add_tax` to do part of its work. Big programs are made from small functions like these.

## [python_full] More function features (optional)

Read this after the steps above feel easy.

### Return two values

```python
def smallest_and_largest(numbers):
    return min(numbers), max(numbers)

low, high = smallest_and_largest([28, 33, 31])
print("lowest:", low)
print("highest:", high)
```

```output
lowest: 28
highest: 33
```

The function returns two values, and `low, high` catches them in the same order.

### Any number of values

```python
def add_all(*numbers):
    return sum(numbers)

print(add_all(1, 2, 3))
print(add_all(10, 20))
```

```output
6
30
```

The `*` means "collect all the values that are given".

### Any number of named values

```python
def show_student(name, **details):
    print(name)
    print(details)

show_student("Asha", city="Chennai", age=20)
```

```output
Asha
{'city': 'Chennai', 'age': 20}
```

The `**` collects the named values in a dictionary.

### Be careful with a list as a default value

```python
def add_item(item, cart=None):
    if cart is None:
        cart = []
    cart.append(item)
    return cart

print(add_item("pen"))
print(add_item("book"))
```

```output
['pen']
['book']
```

Write `cart=None`, not `cart=[]`. Python makes a default list only once, so with `cart=[]` the second call would still contain the pen.

## [mistakes] Common mistakes

- **Forgetting the brackets.** `greet` does nothing. `greet("Asha")` runs the function.
- **Using `print` when you need `return`.** The answer is shown but cannot be used again.
- **Forgetting to indent.** The steps must be 4 spaces inside.
- **Calling a function before it is defined.** Put `def` first, then the call below it.
- **Giving the wrong number of values.** `add(2)` fails if the function needs two.
- **Making one function do everything.** Keep each function to one job.

## [summary] Key takeaways

- `def` makes a function, and the brackets `()` call it.
- Parameters are the values that go **in**.
- `return` gives the answer that comes **out**.
- `print` shows a value; `return` gives it back so you can use it.
- A default value is used when the caller gives nothing.
- Variables made inside a function stay inside it.
