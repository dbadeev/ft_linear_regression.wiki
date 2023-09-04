# Проект FT Linear Regression

---
## Постановка задачи:

Пусть $\Large y$ - цены на автомобили, $\Large x$ - их соответствующие пробеги. <br>
Нужно построить регрессионную модель, предсказывающую стоимость автомобиля по его пробегу на основе данных из датасета.


---
## Решение

**_Регрессия_** — способ выбрать из семейства функций ту, которая минимизирует функцию потерь. <br><br>
Регрессионная модель в случае одного признака описывается формулой $\Large y = a + bx$. <br><br>
**Наша цель** подобрать коэффициенты $\Large a$ и $\Large b$ так, чтобы функция потерь средней суммы квадратов отклонений регрессанта от модели $\Large MSE$ (_Mean Squared Errors_) достигла минимума: 

$\qquad \qquad \qquad \Large MSE(y, \hat y(a, b, x)) = \frac {1}{N} \cdot  \sum\limits_{i=1}^{N}(y_i - \hat y_i)^2 \rightarrow min$, где 

$\qquad \Large y_i$ - наблюдаемые значения, <br>
$\qquad \Large \hat y_i = a + bx_i$, где 
$\qquad \Large x_i$ - признак (регрессор) $\Large i$-го эксперимента, <br> 
$\qquad \Large N$ - количество экспериментов. 

 <br>

Для нахождения минимума, воспользуемся _методом градиентного спуска_. <br>
Т.е. зафиксировав некоторые начальные $\Large a$ и $\Large b$ (по требованиям в Проекте они берутся равными $\Large 0$), будем двигаться по $\Large MSE$ в направлении антиградиента (т.е. уменьшения функции) к минимуму, на каждом шаге изменяя новые $\Large a$ и $\Large b$ на небольшие значения. <br>
Поскольку $\Large MSE$ - квадратичная функция, этот минимум - единственный. 

Вычислим градиент (частные производные) $\Large MSE$  по $\Large a$ и $\Large b$, используя формулу нахождения производной сложной функции (если $\Large {\displaystyle h(x)=f(g(x))}$, то $\Large {\displaystyle h'(x)=f'(g(x))g'(x)}$):

Для $\Large a$: $\qquad \Large \frac {\partial MSE}{\partial a} = \frac {\partial MSE}{\partial \hat y} \cdot \frac {\partial \hat y}{\partial a} = \frac{2}{N} \cdot \sum\limits_{i=1}^{N} 2(y_i - \hat y_i) \cdot (-1) = - \frac{2}{N} \cdot \sum\limits_{i=1}^{N}(y_i - \hat y_i)$ <br>
Для $\Large b$: $\qquad \Large \frac {\partial MSE}{\partial b} = \frac {\partial MSE}{\partial \hat y} \cdot \frac {\partial \hat y}{\partial b} = \frac{1}{N} \cdot\sum\limits_{i=1}^{N} 2 \cdot (y_i - \hat y_i) \cdot (-x_i) = - \frac{2}{N} \cdot \sum\limits_{i=1}^{N}x_i(y_i - \hat y_i)$


Метод градиентного спуска
    1. Фиксируем начальные значения параметров $$a_0 = 0, \; b_0 = 0$$
    2. Вычисляем новые значения параметров $$a_{new}, \; b_{new}$$ относительно текущих значений $$a_{cnt}, \; b_{cnt}$$, двигаясь в сторону антиградиента частной производной $$MSE$$ (т.е., если ч.п. положительна, то она в этой точке возрастает и наоборот) с шагом коэффициента обучения (learning rate) $$\eta = 0.2$$
        
                $$\Large a_{new} = a_{cnt} - \frac {1}{N} \cdot \eta \frac {\partial MSE}{\partial a}$$
                
                $$\Large b_{new} = b_{cnt} - \frac {1}{N} \cdot \eta \frac {\partial MSE}{\partial b}$$
    
    1. Повторяем тренировку модели (п.2) заданное в параметре $$\Large epochs$$ количество раз, либо пока разница между значением функции потерь на текущем и предыдущем шагах не окажется меньше заданного значения $$\Large \Delta_{loss}$$:
        
                $$\Large MSE_{(cnt\_step)} - MSE_{(cnt\_step - 1)} < \Delta_{loss}$$

В качестве базового, для регуляризированных значений данных, возьмем 

$\Large \Delta_{loss} = 1e^{-12}$.

Регуляризация и дерегуляризация коэффициентов $$\Large a, b$$

Регуляризация необходима, т.к. при вычислении значений функции $$MSE$$ получаются очень большие числа.
Цель данного раздела - показать взаимосвязь для различных начальных и регулиризированных значений. 
В программе будет использоваться лишь часть из полученных формул. 

Начальная формула:

    
    $$\Large y = a + bx$$
    

Регуляризатор - минимакс. После применения регуляризатора, новые значения попадают в отрезок $$[0.0, 1.0]$$: 


    $$\Large y_{reg} = \frac{y-y_{min}}{\Delta_y}, \qquad \Delta_y = y_{max} - y_{min}$$
    
     $$\Large x_{reg} = \frac{x-x_{min}}{\Delta_x},\qquad \Delta_x = x_{max} - x_{min}$$

Подставляя в начальную формулу новые значения $$\Large y_{new}, \; x_{new}$$ ($$\Large a_{reg}, \; b_{reg}$$ будут также отличаться от начальных $$\Large a, \; b$$) получим:

$$\Large \frac{y-y_{min}}{\Delta_y} = a_{reg} + b_{reg}\frac{x - x_{min}}{\Delta_{x}}$$

Выразим $$\Large y$$ через новые значения:
$$\Large y = \stackrel{\huge a} {\overline {(\Delta_y \cdot (a_{reg}- b_{reg}\cdot \frac{x_{min}}{\Delta_x}) + y_{min})}} + \stackrel{\huge b} {\overline {(b_{reg}\cdot \frac {\Delta_y}{\Delta_x})}} x$$

Для первоначальных значений $$\Large a,\; b$$   получаем:

$$\Large a = \Delta_y \cdot (a_{reg}- b_{reg} \cdot \frac{x_{min}}{\Delta_x}) + y_{min}$$

$$\Large b =  b_{reg}\cdot \frac {\Delta_y}{\Delta_x}$$

Соответственно,

$$\Large a = {\Delta_y} \cdot {a_{reg}} - {x_{min}} \cdot \frac {\Delta_y} {\Delta_x} \cdot b_{reg} + y_{min}$$

$$\Large b =  b_{reg} \cdot \frac {\Delta_y}{\Delta_x}$$

И, окончательно:

$$\Large a = a_{reg} \cdot ({y_{max} - y_{min}}) - b_{reg} \cdot x_{min} \cdot  \frac {y_{max} - y_{min}}{x_{max} - x_{min}} + y_{min}$$

$$\Large b =  b_{reg} \cdot \frac {y_{max} - y_{min}} {x_{max} - x_{min}}$$ 
 
 Регуляризованные коэффициенты $$\Large a_{reg}, b_{reg}$$ выражаются через первоначальных значения $$\Large a,\; b$$   так:
 
 $$\Large b_{reg} =  b \cdot \frac {\Delta_x}{\Delta_y} =  b \cdot \frac {x_{max} - x_{min}} {y_{max} - y_{min}}$$
 
 $$\Large a_{reg} = \frac {a} {{y_{max} - y_{min}}} + \frac {b_{reg} \cdot x_{min}}{x_{max} - x_{min}} - \frac {y_{min}}{{{y_{max} - y_{min}}}} = \frac {a - y_{min}} {{y_{max} - y_{min}}} + \frac {b \cdot x_{min}}{y_{max} - y_{min}} = \frac {a + {b \cdot x_{min}} - y_{min}} {y_{max} - y_{min}}$$
 
 Т.е. при начальных  $$\Large a = b = 0:$$    $$\Large b_{reg} = 0, \; a_{reg} = - \frac {y_{min}} {y_{max} - y_{min}}$$
 
 Выражение для линейной регрессии через регуляризованные коэффициенты $$\Large a_{reg}, b_{reg}$$ также можно представить в виде:
 $$\Large y = {\Delta_y} \cdot {a_{reg}} - {x_{min}} \cdot \frac {\Delta_y} {\Delta_x} \cdot b_{reg} + y_{min} + (b_{reg} \cdot \frac {\Delta_y}{\Delta_x}) \cdot x = {\Delta_y} \cdot {a_{reg}} + b_{reg} \cdot \frac {\Delta_y}{\Delta_x} \cdot(x - x_{min}) + y_{min}$$
 
 Значения $$\Large x, \; y$$ через соответствующие $$\Large x_{reg}, \;y_{reg}$$:


    $$\Large y = y_{reg} \cdot \Delta_y + y_{min}$$
    
    $$\Large x = x_{reg} \cdot \Delta_x +x_{min},$$ 
    где
            $$\Large \Delta_y = y_{max} - y_{min}$$
            $$\Large \Delta_x = x_{max} - x_{min}$$


Модель и результаты

Модель тренировалась со следующими параметрами:

$$\Large \eta = 0.2; \quad epochs = 1500; \quad \Delta_{loss} = 1e^{-12}$$

Для коэффициентов $$a, b$$ получен следующий результат:

$$\Large [a, b] = [8499.586138425148, -0.021448835093484494]$$

Для достижения указанных результатов при заданном $$\Delta_{loss}$$, хватило $$1243 \; epochs$$.


Оценка качества модели линейной регрессии
1. Средняя квадратичная ошибка (Mean Squared Error, MSE)
    Служит для сравнения моделей, но не для оценки качества модели с т.з. решения задачи. Выделяет грубые ошибки за счет возведения в квадрат ошибки прогноза. 
    Чувствительна к выбросам.
    
        $$\Large MSE =\frac {1} {N}\sum\limits_{i=1}^{N}(y_i - \hat y_i)^2$$, где 
            $$\Large y_i$$ - наблюдаемые значения, 
            $$\Large \hat y_i = a + bx_i$$, где 
                    $$\Large x_i$$ - признак (регрессор) $$\Large i$$-го эксперимента, 
            $$\Large N$$ - количество экспериментов. 
![Mean Squared Error Representation](https://vitalflux.com/wp-content/uploads/2020/09/Regression-terminologies-Page-2-1024x619.png)

            
2. Коэффициент детерминации (R-squared statistic)
    Нормированная среднеквадратичная ошибка. Выражается через $$SSR$$ (Sum of Squares Regression) и $$SST$$ (Sum of Squares Total).
    Если значение близко к единице, то модель хорошо объясняет данные. 
    
            $$\Large R^2 = \dfrac{SSR}{SST} = \dfrac{\sum \limits_{i=1}^{n}(\hat y_i - \overline y)^2}{\sum \limits_{i=1}^{n}(y_i - \overline{y})^2}$$, где
            $$\Large y_i$$ - наблюдаемые значения, 
            $$\Large \hat y_i = a + bx_i$$, где 
                    $$\Large x_i$$ - признак (регрессор) $$\Large i$$-го эксперимента, 
            $$\Large \overline y = \dfrac{\sum \limits_{i=1}^{n}y_i}{n}$$, среднее наблюдаемых значений,
            $$\Large n$$ - количество экспериментов. 
