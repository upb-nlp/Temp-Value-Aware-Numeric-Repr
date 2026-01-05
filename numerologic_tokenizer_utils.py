import re

def redo_string_numerologic(text):
    pattern = re.compile(r'-?\d+\.\d+|-?\d+')
    
    def replacer(match):
        number = match.group(0)
        abs_number = number.lstrip('-')
        
        if '.' in abs_number:
            integer_part, decimal_part = abs_number.split('.')
            digit_count = len(integer_part)
            decimal_count = len(decimal_part)
            annotation = f"<sn>{digit_count}.{decimal_count}<mn>{number}<en>"
        else:
            digit_count = len(abs_number)
            annotation = f"<sn>{digit_count}<mn>{number}<en>"
        
        return annotation
    
    return pattern.sub(replacer, text)

