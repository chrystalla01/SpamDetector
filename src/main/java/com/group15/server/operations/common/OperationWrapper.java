package com.group15.server.operations.common;

import com.group15.server.operations.common.types.AbstractExclusiveAccessOperation;

public class OperationWrapper<T extends Operation<?>> implements Comparable<OperationWrapper<T>>{

    private T wrappedOp;
    private final int priority; 

    public OperationWrapper(T operation){
        this.wrappedOp = operation;
        if(this.wrappedOp instanceof AbstractExclusiveAccessOperation){
            this.priority = 0;
        } else {
            this.priority = 5;
        }
    }

    public OperationWrapper(T operation, int priority){
        this.wrappedOp = operation;
        this.priority = priority;
    }

    protected int getPriority(){
        return this.priority;
    }

    public T getOperation(){
        return this.wrappedOp;
    }

    @Override
    public int compareTo(OperationWrapper<T> arg0) {
        return Integer.compare(this.priority, arg0.getPriority());
    }
}
