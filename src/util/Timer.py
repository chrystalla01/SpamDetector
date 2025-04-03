
import time

# Define and initialize the global variable
start_time = 0.0
timer_running = False

def start_timer():
    """Start the timer"""
    global start_time
    global timer_running
    if(not timer_running):
        start_time = time.time()
        timer_running = True
    else:
        from util.ClassifierAdapter import warn
        warn("Tried starting timer while one already running")

def end_timer():
    """End timer and calculate the time since the last call start of the timer"""
    global timer_running
    if(timer_running):
        global start_time
        from util.ClassifierAdapter import info
        end_time = time.time()
        elapsed_time = end_time - start_time
        timer_running = False
        info(f"[Timer] Process took: {elapsed_time:.2f} seconds")
    else:
        from util.ClassifierAdapter import warn
        warn("Tried stopping timer when no timer running")
    
    
