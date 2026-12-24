# Understanding Recommendation Systems

## Overview

While exploring Twitter's 2023 recommendation system, I learned that the For You feed works through multiple stages. First, the system collects potential tweets from accounts a user follows and from other accounts that might interest them. It uses information about user interactions and social connections to discover relevant content. Two interesting concepts I came across were **Real Graph**, which helps understand relationships between users based on their interactions, and **SimClusters**, which groups users and tweets based on shared interests and communities.

The collected tweets are then evaluated and ranked using machine learning models that consider user behaviour, such as likes, replies, reposts, and clicks. Before appearing in the feed, some tweets may also be filtered to maintain content quality and follow platform rules.

What I found particularly interesting was how finding relevant tweets and deciding which ones to show first are separate processes. A similar approach could be applied to Dahype by first identifying relevant spheres and then ranking them based on users' interests, activities, and social connections.

## Sources

1. [Twitter Recommendation Algorithm – Official GitHub Repository](https://github.com/twitter/the-algorithm)
2. **YouTube Video:** [Twitter Recommendation Algorithm | Twitter Recommendation Algorithm Open Source | System Design](https://youtu.be/jaIk9StYtfk)