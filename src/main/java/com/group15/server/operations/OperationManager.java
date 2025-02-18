package com.group15.server.operations;

import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.ThreadPoolExecutor;

import com.group15.server.operations.common.ConcurrentPriorityMap;
import com.group15.server.operations.common.Operation;
import com.group15.server.operations.common.OperationQueue;
import com.group15.server.operations.common.OperationWrapper;
import com.group15.server.operations.daemons.UserOpScheduler;
import com.group15.server.utils.logger.Log;

public class OperationManager {
    
    private ExecutorService userJobExecutor = Executors.newFixedThreadPool(10);

    private ExecutorService backgroundTaskExecutor = Executors.newFixedThreadPool(10);

    private ExecutorService serverJobExecutor = Executors.newFixedThreadPool(2);

    private ConcurrentPriorityMap<String, OperationQueue<Operation<?>>> userQueues = new ConcurrentPriorityMap<>();

    static private OperationManager instance;

    static private OperationManager Instance(){
        if(instance == null){
            instance = new OperationManager();
        }
        return instance;
    }

    /**
     * Starts the internal scheduler for user job queues as one of the deamons, making the operations manager ready to use
     */
    static public void start(){
        Instance().backgroundTaskExecutor.submit(UserOpScheduler.Init(UserOpScheduler.AvailableSchedulers.ROUNDROBIN, Instance().userQueues, Instance().userJobExecutor));
        //submitDaemon(JobQueueCleanup.Init());
    }

    static public <T> void submitDaemon(Callable<T> callable){
        // Resize thread pool TODO dynamic resizing does not work
        //ThreadPoolExecutor threadPool = ((ThreadPoolExecutor)Instance().backgroundTaskExecutor);
        //threadPool.setCorePoolSize(threadPool.getCorePoolSize()+1);

        Instance().backgroundTaskExecutor.submit(callable);
        Log.debug("Submitted new server daemon : " + callable.getClass().getSimpleName());
    }

    static public <T> Future<T> submitCallable(Callable<T> callable){
        Log.debug("Submitting job...");
        return Instance().serverJobExecutor.submit(callable);
    }

    /**
     * Submit operation of a specific connected user
     * @param id id identifying user/session id
     * @param runnable operation
     * @return future
     */
    static public <T> Future<T> submitOperation(String id, Operation<T> operation) {
        Log.debug("Submitting job...");
        OperationQueue<Operation<?>> queue = Instance().userQueues.get(id);
        if(queue == null){
            queue = new OperationQueue<>();
            Instance().userQueues.put(id, queue);
        }
        queue.add(new OperationWrapper<>(operation));
        UserOpScheduler.wakeup();
        return new FutureTask<T>(operation);
    }

    /**
     * Submit operation of a specific connected user with a specified priority
     * @param id       id identifying user/session id
     * @param runnable operation
     * @param priority
     * @return future
     */
    static public <T> Future<T> submitOperation(String id, Operation<T> operation, int priority) {
        Log.debug("Submitting job...");
        OperationQueue<Operation<?>> queue = Instance().userQueues.get(id);
        if (queue == null) {
            queue = new OperationQueue<>();
            Instance().userQueues.put(id, queue);
        }
        queue.add(new OperationWrapper<>(operation, priority));
        UserOpScheduler.wakeup();
        return new FutureTask<T>(operation);
    }



}
