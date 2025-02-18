package com.group15.server.operations.daemons;

import java.util.concurrent.ExecutorService;

import com.group15.server.operations.common.AbstractOperation;
import com.group15.server.operations.common.ConcurrentPriorityMap;
import com.group15.server.operations.common.Operation;
import com.group15.server.operations.common.OperationQueue;
import com.group15.server.operations.daemons.schedulers.RoundrobinScheduler;
import com.group15.server.operations.daemons.schedulers.Scheduler;

public class UserOpScheduler extends AbstractOperation<Boolean>{

    public enum AvailableSchedulers{
        ROUNDROBIN;
    }

    private final AbstractOperation<Boolean> scheduler;

    private static UserOpScheduler instance;

    static public UserOpScheduler Init(AvailableSchedulers implementation, ConcurrentPriorityMap<String, OperationQueue<Operation<?>>> userQueues, ExecutorService workerPool){
        if(instance == null){
            instance = new UserOpScheduler(implementation, userQueues, workerPool);
        }
        return instance;
    }

    private UserOpScheduler(AvailableSchedulers implementation, ConcurrentPriorityMap<String, OperationQueue<Operation<?>>> userQueues, ExecutorService workerPool){
        switch(implementation){
            case ROUNDROBIN -> {
                this.scheduler = new RoundrobinScheduler(userQueues, workerPool);
            }
            default -> {
                this.scheduler = new RoundrobinScheduler(userQueues, workerPool);
            }
        }
    }

    @Override
    public Boolean call() throws Exception {
        return scheduler.call();
    }

    @Override
    public void cleanClose() {
        scheduler.cleanClose();
    }

    static public void wakeup(){
        Scheduler scheduler = ((Scheduler)instance.scheduler);
        scheduler.wakeup();
    }

}
